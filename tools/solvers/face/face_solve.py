#!/usr/bin/env python3
"""Face solve: the whole face found in one solve, every goal a soft target, smoothness between them.

    python3 tools/solvers/face/face_solve.py REST.json EYES.json GOALS.json OUT.json [k=v ...]

    REST   the head as the Face Creator built it, before any of our passes (w4): read only for the hollow's depth
    EYES   the head after the eye build (o1): the lids, canthi and eyeball seat are taken from it and held
    GOALS  the head after the passes that set the large forms and the stress lines (face_outline, face_planes,
           perioral_fat; t3): each pass's move is read as a goal, not applied

John 2026-12-15: "mouth chin and nose connection get it right and nose to eye connection", "everything solved
together". The passes ran one after the other, each moving the skin inside its own zone and fading to nothing at the
zone's edge. Every edge left a line: the relief map (fine curvature of the front view) shows a ring round each eye at
the eye build's edge, straight lines at face_planes' nose and fold zones, and doubled lines along perioral_fat's fold
and chin line. None of those lines is anatomy; they are where one pass stopped.

Here the passes only say where the skin should go. One solve finds the displacement d from the rest head that

    minimises   sum_i  m_i w_i |d_i - t_i|^2   +   lam * d' L' M^-1 L d

(the displacement's bilaplacian energy: Sorkine et al. 2004, "Laplacian surface editing"; Jacobson et al. 2010,
"Mixed finite elements for variational surface modeling"; Botsch & Sorkine 2008, "On linear variational surface
deformation methods"). L is the cotangent Laplacian and M the lumped area mass, so the result does not depend on how
the mesh is cut. Because the smoothness is on the displacement and not on the surface, the rest head's own detail
(lips, nostrils, the lid folds) is kept, and only the changes are blended. A seam in a pass's move is a short wave in d
and is filtered out; a goal whose shape is wider than SCALE (a fold, a fat pad, the cheek's form) passes through.

Targets t_i and weights w_i:
  lids     the eye build's own positions, held over the tarsal plates (10 mm above the opening, 5 mm below, narrowing to
           the canthi) and on every surface behind the front skin (the lid shell's lining, the socket)
  hollow   the skin between the nasal bridge and the medial canthus goes back to the rest head's surface. The eye build
           pushed it 6 to 9 mm forward (at x 8-12 mm, eye height), making a convex ramp where the anatomy has a concave
           turn from the bridge's side wall into the orbit. The canthus itself sits 14 mm behind the sellion on both
           heads, inside the measured endocanthion-to-sellion distance of 19-25 mm (3D Facial Normotypes, PMC13666107,
           Table 5; with half the intercanthal width across, 10.7 to 19.5 mm of it is depth), so only the skin between
           moves.
  goals    every other point: the passes' combined move, weight 1

hollow=1 (off by default) tears at the inner corner: the eye build's mesh there is folded and its lower lid sits 4 to 5
mm in front of the rest head's skin, so the hollow has to be rebuilt in the eye build, not pulled into place here.
"""
import os, sys, json, time, hashlib
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'gauges', 'face'))
import face_flows as FF
import plane_breaks as PB

SCALE = 5.0      # (mm: the wavelength the smoothness halves. EXPERIMENTAL: shorter than the narrowest goal the anatomy sets
                 #  (the fold's septum, 4 mm either side: perioral_fat; the modiolus ~1 cm thick: plasticsurgerykey), longer
                 #  than the passes' seams (1 to 2 mm wide on the relief map))
MID_R, MID_DOWN = 9.0, 22.0      # mm (E): the widest hollow the cheek's fat fills, and how far below the lower lid's tarsus its region reaches (to about the nose's wing)
HOLD = 1e3       # (weight of the eye build on the lids)
TARS_UP, TARS_DOWN = 10.0, 5.0      # (mm: the tarsal plates' heights, upper and lower: Tarsus (eyelids), Wikipedia, after Gray's Anatomy)
LID_A, LID_B, LID_FADE = 17.0, 12.0, 2.5      # (mm: the box searched for the eye opening about each eye centre, and the hold's fade out, EXPERIMENTAL)
CANTHUS_NORM = 15.7      # (mm off the midline: half the intercanthal width, 31.4 +- 2.8 mm in women, PMC6714104; reported against hers)
CARUNCLE = 1.5      # (mm from the eye opening's inner end to the endocanthion: the caruncle and the lids' meeting, EXPERIMENTAL)      # (mm: the held ellipse's half axes about each eye centre, and its fade out)
HOLLOW_X = (2.0, -1.0); HOLLOW_Y = (-10.0, 9.0); HOLLOW_FADE = 6.0      # (mm off the midline, and about the eyes' height)


def _s(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def _key(*parts):
    h = hashlib.sha1()
    for p in parts: h.update(p.tobytes() if isinstance(p, np.ndarray) else json.dumps(p, sort_keys=True).encode())
    return h.hexdigest()[:16]


def _code():
    """the solver's code, without comments and docstrings (so a note does not rebuild the solve)"""
    import ast
    tree = ast.parse(open(os.path.abspath(__file__)).read())
    for nd in ast.walk(tree):
        if isinstance(nd, (ast.FunctionDef, ast.Module)) and nd.body and isinstance(nd.body[0], ast.Expr) and isinstance(getattr(nd.body[0], 'value', None), ast.Constant): nd.body = nd.body[1:] or [ast.Pass()]
    return ast.dump(tree)


def cotan(V, F):
    """cotangent Laplacian (positive semidefinite) and lumped (barycentric) area mass"""
    import scipy.sparse as sp
    n = len(V); I, J, W = [], [], []; A = np.zeros(n)
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    for k in range(3):
        i, j, o = F[:, (k + 1) % 3], F[:, (k + 2) % 3], F[:, k]
        u, v = V[i] - V[o], V[j] - V[o]; c = 0.5 * np.einsum('ij,ij->i', u, v) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12)
        c = np.clip(c, -5, 5); I += [i, j]; J += [j, i]; W += [c, c]; np.add.at(A, o, area / 3)
    I, J, W = np.concatenate(I), np.concatenate(J), np.concatenate(W)
    Wm = sp.coo_matrix((W, (I, J)), shape=(n, n)).tocsr(); L = sp.diags(np.asarray(Wm.sum(1)).ravel()) - Wm
    return L.tocsc(), np.maximum(A, 1e-6)


def weights(V, F, cs, pr, cache):
    """per point: lid (the eye build's share: 1 on the lids) and hol (the rest head's share in the hollow beside the bridge).
    The lids are held as far from the eye opening as their tarsal plates reach, about 10 mm above it and 5 mm below,
    each "gradually narrowing toward its extremities" (Tarsus (eyelids), Wikipedia, after Gray's Anatomy); the plates'
    medial ends stop at the lacrimal lake, so nothing past the canthus is held. An ellipse round the eye held the skin
    below the inner corner as well, and the hollow pulled against it into a tear."""
    from scipy.ndimage import distance_transform_edt
    from scipy.interpolate import RegularGridInterpolator as RGI
    xs, ys, Z = FF.heightmap(V, F, cs, step=0.5, cache=cache); X, Y = np.meshgrid(xs, ys); st = xs[1] - xs[0]; ey = cs[:, 1].mean()
    lidg = np.zeros(Z.shape)
    for c in cs:
        box = (np.abs(X - c[0]) < 2.0 * LID_A) & (np.abs(Y - c[1]) < 2.0 * LID_B); hole = box & (np.nan_to_num(Z, nan=-999) < c[2] - 1.0) & (np.abs(Y - c[1]) < LID_B)
        out_ = np.sign(c[0]) * (X[hole] - c[0]); hm, hl = -out_.min(), out_.max(); dist = distance_transform_edt(~hole) * st      # (the opening's half widths, toward the nose and toward the ear)
        med = np.sign(c[0]) * (X - c[0]) < 0; tars = np.where(Y > c[1], pr['tarsUp'], pr['tarsDown']) * np.sqrt(np.clip(1 - ((X - c[0]) / np.where(med, hm, hl + 1.0)) ** 2, np.where(med, 0.0, 0.06), 1))      # (medially the plates end at the lacrimal lake: nothing past the opening's inner end is held)
        lidg = np.maximum(lidg, box * (1 - _s(tars, tars + pr['lidFade'], dist)))
    zf = RGI((ys, xs), np.nan_to_num(Z, nan=-1e9), bounds_error=False, fill_value=-1e9, method='nearest')(V[:, [1, 0]]); front = np.abs(V[:, 2] - zf) < 2.0
    lid = RGI((ys, xs), lidg, bounds_error=False, fill_value=0.0)(V[:, [1, 0]]) * front
    x, y = V[:, 0], V[:, 1]; ax = np.abs(x); hx = pr['canthus'] + HOLLOW_X[1]
    hol = _s(HOLLOW_X[0] - HOLLOW_FADE, HOLLOW_X[0], ax) * (1 - _s(hx, hx + HOLLOW_FADE, ax))      # (from the bridge out to the canthus)
    hol *= _s(ey + HOLLOW_Y[0] - HOLLOW_FADE, ey + HOLLOW_Y[0], y) * (1 - _s(ey + HOLLOW_Y[1], ey + HOLLOW_Y[1] + HOLLOW_FADE, y)) * (V[:, 2] > V[:, 2].max() - 60)
    hol *= 1 - lid
    return lid, hol


def canthus(V, F, cs, cache):
    """the endocanthion's distance off the midline: the eye opening's inner end (where the front view sees through the
    lids, within 4 mm of the eyes' height) less CARUNCLE"""
    xs, ys, Z = FF.heightmap(V, F, cs, step=0.5, cache=cache); ey = cs[:, 1].mean(); xin = []
    for side in (-1, 1):
        sel = (ys > ey - 4) & (ys < ey + 4); B = np.nan_to_num(Z[sel], nan=-999) < cs[:, 2].mean() - 1.0; m = (side * xs > 6) & (side * xs < abs(cs[0, 0]))
        xin.append(float(np.min(np.abs(xs[m][B[:, m].any(0)]))))
    return float(np.mean(xin)) - CARUNCLE


def midface(V, F, cs, pr, cache):
    """the cheek's fat under the eye brought up to the lower lid, so the lid runs into the cheek with no outline.
    Under the lower lid's fat (bounded above by the septum's insertion into the tarsus, below by the orbicularis
    retaining ligament, arcing along the rim between the canthi) lie the cheek's compartments: the deep medial cheek
    fat (medially to the pyriform ligament, above to the retaining ligament, just deep to the orbicularis) and the
    medial superficial cheek fat (above to the retaining ligament) (Rohrich and Pessa 2007, via PMC2884915). The tear
    trough ligament starts at the medial canthal tendon's insertion below the anterior lacrimal crest and runs out to
    the medial pupil line (Wong et al. 2012). In a young face those compartments are full to the ligament: the skin
    over them is level with the lid's, a hollow there is the deflation of age. On Warden the eye build brought the
    eyeball and the lower lid 3 mm forward and nothing under the cheek came with them: the lid stood out as a U.
    The fat is modelled as filling every hollow narrower than MID_R across in the region (a grey closing of the front
    depth map: dilation then erosion fills a dip no wider than the disc, and leaves the convex forms as they are), the
    region running from the nose's side wall to below the outer corner and from the lower lid down MID_DOWN mm.
    EXPERIMENTAL: no measured thickness for these compartments was found; MID_R and MID_DOWN are set by the anatomy's
    rule (filled to the ligament), not by a number."""
    from scipy.ndimage import grey_closing, gaussian_filter
    from scipy.interpolate import RegularGridInterpolator as RGI
    xs, ys, Z = FF.heightmap(V, F, cs, step=0.5, cache=cache); st = xs[1] - xs[0]; X, Y = np.meshgrid(xs, ys); ey = cs[:, 1].mean()
    r = int(round(pr['midR'] / st)); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; disc = xx ** 2 + yy ** 2 <= r * r
    Zn = np.where(np.isnan(Z), -1e3, Z); Zc = grey_closing(Zn, footprint=disc); Zc = np.where(np.isnan(Z), np.nan, Zc)
    fill = np.nan_to_num(np.clip(Zc - Z, 0, None)); fill = gaussian_filter(fill, 1.5 / st)
    ax = np.abs(X); top = ey - 4.0      # (the lower lid's tarsus ends about 5 mm under the opening's centre line: TARS_DOWN)
    reg = _s(5.0, 8.0, ax) * (1 - _s(abs(cs[0, 0]) + 14.0, abs(cs[0, 0]) + 20.0, ax)) * (1 - _s(top - 2.0, top + 2.0, Y)) * _s(top - pr['midDown'] - 6.0, top - pr['midDown'], Y)
    g = RGI((ys, xs), fill * reg, bounds_error=False, fill_value=0.0)(V[:, [1, 0]])
    zf = RGI((ys, xs), np.nan_to_num(Z, nan=-1e9), bounds_error=False, fill_value=-1e9, method='nearest')(V[:, [1, 0]]); front = np.abs(V[:, 2] - zf) < 2.0
    out = V.copy(); out[:, 2] += pr['midface'] * g * front; return out


def hidden(V, F, cs, cache):
    """points round the eyes that lie behind the front skin (the lid shell's lining, the socket): they belong to the eye
    build and are held whole, since the front-view targets do not apply to them"""
    from scipy.interpolate import RegularGridInterpolator as RGI
    xs, ys, Z = FF.heightmap(V, F, cs, step=0.5, cache=cache); zf = RGI((ys, xs), np.nan_to_num(Z, nan=-1e9), bounds_error=False, fill_value=-1e9, method='nearest')(V[:, [1, 0]])
    near = np.zeros(len(V), bool)
    for c in cs: near |= ((V[:, 0] - c[0]) / LID_A) ** 2 + ((V[:, 1] - c[1]) / LID_B) ** 2 < 1
    return near & (V[:, 2] < zf - 3.0)      # (3 mm: a front point on a steep slope reads up to ~1.5 mm off the 0.5 mm map)


def main(a):
    rest, eyes, goals, out = a[:4]
    pr = dict(midface=0.0, midR=MID_R, midDown=MID_DOWN, tarsUp=TARS_UP, tarsDown=TARS_DOWN, scale=SCALE, hold=HOLD, lidA=LID_A, lidB=LID_B, lidFade=LID_FADE, hollow=0.0); pr.update({k: float(v) for k, v in (s.split('=') for s in a[4:])})
    cache = os.path.join(os.path.dirname(os.path.abspath(out)), 'cache'); os.makedirs(cache, exist_ok=True); T = {}
    Vr, Fr, _, _ = FF.load(rest); Ve, F, used, cs = FF.load(eyes); Vg, Fg, _, _ = FF.load(goals); n = len(Vr)
    assert len(Vg) == len(Ve) and (Fg == F).all(), 'the goals head must share the eye build\'s mesh'
    t0 = time.time(); R = Ve      # (the eye build is the base: its detail round the eyes is the one wanted. A base read off the rest head brought the rest head's old lids back as ghost lines once the moves were smoothed)
    k = _key(Ve, F); f = os.path.join(cache, 'lap-%s.npz' % k)      # stage 2: the Laplacian on the rest-shaped mesh
    import scipy.sparse as sp
    if os.path.exists(f): z = np.load(f, allow_pickle=True); L = sp.csc_matrix((z['d'], z['i'], z['p']), shape=tuple(z['s'])); M = z['m']
    else: L, M = cotan(R, F); np.savez(f, d=L.data, i=L.indices, p=L.indptr, s=np.array(L.shape), m=M)
    T['laplacian'] = round(time.time() - t0, 1); t0 = time.time()
    pr.setdefault('canthus', canthus(Ve, F, cs, cache)); pr['canthusNorm'] = CANTHUS_NORM
    lid, hol = weights(Ve, F, cs, pr, cache); lid[hidden(Ve, F, cs, cache)] = 1.0      # stage 3: targets and the one solve
    from scipy.interpolate import RegularGridInterpolator as RGI
    xs, ys, Zr = FF.heightmap(Vr, Fr, cs, step=0.5, cache=cache); H = Ve.copy(); H[:, 2] = RGI((ys, xs), np.nan_to_num(Zr, nan=-1e9), bounds_error=False, fill_value=-1e9)(Ve[:, [1, 0]])      # (the hollow's target: the rest head's depth seen from the front, at the same place; on a steep wall the rest surface nearest a point is not under it)
    h = pr['hollow'] * hol[:, None] * (H[:, 2] > -1e8)[:, None]; X = Vg * (1 - h) + H * h
    if pr['midface'] > 0: X = midface(X, F, cs, pr, cache)      # (the cheek's fat under the eye, see midface)
    t = (X - R) * (1 - lid[:, None]) + (Ve - R) * lid[:, None]
    w = 1.0 + pr['hold'] * lid; lam = (pr['scale'] / (2 * np.pi)) ** 4
    k = _key(R, F, t, w, lam, _code()); f = os.path.join(cache, 'solve-%s.npy' % k)
    if os.path.exists(f): d = np.load(f)
    else:
        from scipy.sparse.linalg import splu
        u = np.nonzero(used)[0]; Lu = L[u][:, u]; Mu = M[u]; fx = lid[u] > 0.999; fr = ~fx      # (the lids' core is fixed outright: its own move is not smooth, a soft weight let the lid shell slip)
        A = (sp.diags(Mu * w[u]) + lam * Lu.T @ sp.diags(1 / Mu) @ Lu).tocsc(); Aff = A[fr][:, fr].tocsc(); Afc = A[fr][:, fx]; lu = splu(Aff)
        d = t.copy(); tu = t[u]
        for c in range(3): d[u[fr], c] = lu.solve(Mu[fr] * w[u][fr] * tu[fr, c] - Afc @ tu[fx, c])
        np.save(f, d)
    T['solve'] = round(time.time() - t0, 1)
    V2 = R + d; V2[~used] = Vg[~used]
    D = json.load(open(goals)); D['nt']['v'] = (V2 / FF.K).ravel().tolist()
    gap = np.linalg.norm(d - t, axis=1)[used]
    info = dict(pr, lam=round(lam, 4), goal_gap_p95_mm=round(float(np.percentile(gap, 95)), 3), goal_gap_max_mm=round(float(gap.max()), 3),
                lid_held_max_mm=round(float(np.linalg.norm(V2 - Ve, axis=1)[used & (lid > 0.99)].max()), 3), seconds=T)
    D.setdefault('info', {})['face_solve'] = info; json.dump(D, open(out, 'w')); print(json.dumps(info))


if __name__ == '__main__':
    main(sys.argv[1:])
