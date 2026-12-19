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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast  # noqa: E402      (face_rs when installed; fast.dump writes JSON with the C encoder)

SCALE = 5.0      # (mm: the wavelength the smoothness halves. EXPERIMENTAL: shorter than the narrowest goal the anatomy sets
                 #  (the fold's septum, 4 mm either side: perioral_fat; the modiolus ~1 cm thick: plasticsurgerykey), longer
                 #  than the passes' seams (1 to 2 mm wide on the relief map))
MID_R, MID_DOWN = 9.0, 22.0      # mm (E): the widest hollow the cheek's fat fills, and how far below the lower lid's tarsus its region reaches (to about the nose's wing)
HOLD = 1e3       # (weight of the eye build on the lids)
TARS_UP, TARS_DOWN = 10.0, 5.0      # (mm: the tarsal plates' heights, upper and lower: Tarsus (eyelids), Wikipedia, after Gray's Anatomy)
LID_A, LID_B, LID_FADE = 17.0, 12.0, 2.5      # (mm: the box searched for the eye opening about each eye centre, and the hold's fade out, EXPERIMENTAL)
CANTHUS_NORM = 15.7      # (mm off the midline: half the intercanthal width, 31.4 +- 2.8 mm in women, PMC6714104; reported against hers)
CORNEA = 13.21      # (mm from the eyeball's centre to the cornea's apex in the eye build: read off eye_region's frame, where the rim's bone sits rim_back behind it)
CARUNCLE = 1.5      # (mm from the eye opening's inner end to the endocanthion: the caruncle and the lids' meeting, EXPERIMENTAL)      # (mm: the held ellipse's half axes about each eye centre, and its fade out)
HOLLOW_X = (2.0, -1.0); HOLLOW_Y = (-10.0, 9.0); HOLLOW_FADE = 6.0      # (mm off the midline, and about the eyes' height)
# the midface under the eye, solved from its anatomy (see midface_constraints)
LIG_K = (40.0, 8.0, 40.0)      # (tie stiffness per mm^2, against the goals' 1: the tear trough ligament, the ORL's middle, its inferolateral part. The ORL is "weakest centrally and tightest over the inferolateral orbital rim" (Muzaffar et al. 2002, PubMed 12172154); the tear trough ligament is a true osteocutaneous ligament (Wong et al. 2012). The numbers are EXPERIMENTAL)
LIG_TH = (195.0, 345.0)      # (degrees round the eye, 180 the nose, 270 straight down: from just below the medial canthal tendon round to below the outer corner)
LIG_SIG = 1.0      # (mm: the tie's spread either side of its line, E)
CUT_MED, CUT_LAT, CUT_DOWN, CUT_FADE = (8.0, 11.0), (46.0, 52.0), 32.0, 6.0      # (mm: the region whose depth comes from the constraints, not from the eye build's ring: off the midline, and below the eyes; it stops above the nose's wing so the perioral pass's nasolabial fat is left as it is. E)
GOAL_CUT = 0.02      # (the goals' weight on depth inside it, E: small, so the shape is the ties', the pads' and the lids')
PAD_SPLIT = (28.0, 33.0)      # (mm off the midline: the medial and middle cheek compartments meet near the mid-pupil line (Rohrich and Pessa 2007), faded)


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


def cotan_rs(V, F):
    """cotan() in Rust (face_rs.cotan): the same L and M to rounding"""
    import scipy.sparse as sp
    ip, ix, dv, M = fast.FR().cotan(np.ascontiguousarray(V, float), np.ascontiguousarray(F, np.int64)); n = len(V)
    return sp.csr_matrix((dv, ix, ip), shape=(n, n)).tocsc(), M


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
        if pr.get('canthHold', 0) > 0: tars = np.where(med, (tars ** 4 + pr['canthHold'] ** 4) ** 0.25, tars)      # (a smooth maximum: a hard one left a corner in the hold where the plate's taper met the band)      # (EXPERIMENTAL: the lids do not end where the tarsal plates do. Their lacrimal part runs on to the canthus, carried by the medial canthal tendon, whose superficial band is about 2.4 mm wide (Medial palpebral ligament, Wikipedia, citing a morphometric study) and splits to both lids. With no hold there the 10 mm blend smoothed the lower lid's inner 4 mm away: at 30 and 60 degrees below the corner the eye build stood 2 to 4 mm proud and the solve returned it to the rest head, the band John drew round the corner, 2026-12-18)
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


def midface_constraints(V, F, cs, pr, lid, front, Zr, xs, ys, M):
    """the midface under the eye as the anatomy builds it: bone, ligaments, fat pads that keep their volume, one skin.

    Bone frame: the orbit's rim from CT (eye_hollow: rim_rho, the rim behind the cornea's apex, Kim et al. 2017) and
      the soft tissue over it along the skin's normal (rim_tissue: De Greef et al. 2006, suborbital 9.4 mm, lateral
      nasal 3.7). The skin over the rim is a curve P(theta) = bone + tissue * n.
    Ligaments: the tear trough ligament starts at the medial canthal tendon's insertion below the anterior lacrimal crest
      and runs to the mid-pupil line, where it continues as the orbicularis retaining ligament (ORL) along the rim
      (Wong et al. 2012). They tie the skin to the rim: tension-only springs on P (a tether lets the skin lie deeper,
      never further out), stiffness LIG_K.
    Fat pads: above the tie, the infraorbital compartment (between the septum's insertion on the tarsus and the ORL);
      below it, the medial cheek (deep and superficial medial fat, which lie one over the other under the same skin)
      and the middle cheek, split at the mid-pupil line (Rohrich and Pessa 2007, via PMC2884915). Fat is held in closed
      compartments and keeps its volume: each pad's volume is held equal to the rest head's (a hard constraint; its
      Lagrange multiplier is the pad's pressure).
    Skin: inside the region the depth is smoothed on the surface itself (not on the displacement), so the eye build's
      ring sheet, which carried the fold under the inner corner, no longer sets the shape there: the lids above (held),
      the ties, the pads' volumes and the face round the region do.
    Returns per point: the region's share sU, the pads' shares (6 x n, three each side), the ties' stiffness and target
    depth, the pads' target volume change, and the tie curve (for the gauges)."""
    import eye_hollow as EH
    from scipy.interpolate import RegularGridInterpolator as RGI
    Zn = np.nan_to_num(Zr, nan=np.nanmin(Zr)); st = xs[1] - xs[0]; gy, gx = np.gradient(Zn, st)
    f = lambda A, q: RGI((ys, xs), A, bounds_error=False, fill_value=0.0)(q)
    ehp = EH.defaults(); th = np.arange(180.0, 360.0, 0.5); rho, bk, T = EH.rim_rho(th, ehp), EH.rim_back(th, ehp), EH.rim_tissue(th, ehp)
    x, y = V[:, 0], V[:, 1]; n = len(V); sU = np.zeros(n); kt = np.zeros(n); zt = np.zeros(n); pads = []; curves = []
    for c in cs:
        sg = np.sign(c[0]); apex = c[2] + pr['cornea']
        B = np.c_[c[0] + sg * rho * np.cos(np.radians(th)), c[1] + rho * np.sin(np.radians(th)), apex - bk]; P = B.copy()
        for _ in range(3):
            q = P[:, [1, 0]]; nn = np.c_[-f(gx, q), -f(gy, q), np.ones(len(q))]; nn /= np.linalg.norm(nn, axis=1)[:, None]; P = B + T[:, None] * nn
        curves.append(dict(th=th, P=P))
        ax = sg * (x - c[0]) + abs(c[0]); side = sg * x > 0      # (mm off the midline on this side)
        reg = side * front * (1 - lid) * _s(*CUT_MED, ax) * (1 - _s(*CUT_LAT, ax)) * (1 - _s(c[1] - 4.0, c[1] - 1.0, y)) * _s(c[1] - CUT_DOWN - CUT_FADE, c[1] - CUT_DOWN, y)
        sU = np.maximum(sU, reg)
        m = (th >= 195) & (th <= 330); o = np.argsort(np.abs(P[m, 0])); yorl = np.interp(np.abs(x), np.abs(P[m, 0])[o], P[m, 1][o])
        above = _s(-1.5, 1.5, y - yorl); lat = _s(*PAD_SPLIT, np.abs(x))
        pads += [reg * above, reg * (1 - above) * (1 - lat), reg * (1 - above) * lat]
        tl = (th >= LIG_TH[0]) & (th <= LIG_TH[1]); Pt = P[tl]; tht = th[tl]
        kk = LIG_K[1] + (LIG_K[0] - LIG_K[1]) * (1 - _s(235.0, 260.0, tht)) + (LIG_K[2] - LIG_K[1]) * _s(290.0, 315.0, tht)
        from scipy.spatial import cKDTree
        dd, ii = cKDTree(Pt[:, :2]).query(V[:, :2]); g = side * front * np.exp(-0.5 * (dd / LIG_SIG) ** 2) * (dd < 3 * LIG_SIG) * pr['ligaments']
        upd = g * kk[ii] > kt; kt = np.where(upd, g * kk[ii], kt); zt = np.where(upd, Pt[ii, 2], zt)
    return sU, np.array(pads), kt, zt, curves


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
    pr = dict(midface=0.0, midR=MID_R, midDown=MID_DOWN, tarsUp=TARS_UP, tarsDown=TARS_DOWN, scale=SCALE, hold=HOLD, lidA=LID_A, lidB=LID_B, lidFade=LID_FADE, hollow=0.0, canthHold=0.0, constraints=1.0, ligaments=1.0, cornea=CORNEA, goalCut=GOAL_CUT); pr.update({k: float(v) for k, v in (s.split('=') for s in a[4:])})
    cache = os.path.join(os.path.dirname(os.path.abspath(out)), 'cache'); os.makedirs(cache, exist_ok=True); T = {}
    Vr, Fr, _, _ = FF.load(rest); Ve, F, used, cs = FF.load(eyes); Vg, Fg, _, _ = FF.load(goals); n = len(Vr)
    assert len(Vg) == len(Ve) and (Fg == F).all(), 'the goals head must share the eye build\'s mesh'
    t0 = time.time(); R = Ve      # (the eye build is the base: its detail round the eyes is the one wanted. A base read off the rest head brought the rest head's old lids back as ghost lines once the moves were smoothed)
    k = _key(Ve, F); f = os.path.join(cache, 'lap-%s.npz' % k)      # stage 2: the Laplacian on the rest-shaped mesh
    import scipy.sparse as sp
    if os.path.exists(f): z = np.load(f, allow_pickle=True); L = sp.csc_matrix((z['d'], z['i'], z['p']), shape=tuple(z['s'])); M = z['m']
    else: L, M = (cotan_rs(R, F) if fast.backend() == 'rust' else cotan(R, F)); np.savez(f, d=L.data, i=L.indices, p=L.indptr, s=np.array(L.shape), m=M)
    T['laplacian'] = round(time.time() - t0, 1); t0 = time.time()
    pr.setdefault('canthus', canthus(Ve, F, cs, cache)); pr['canthusNorm'] = CANTHUS_NORM
    lid, hol = weights(Ve, F, cs, pr, cache); lid[hidden(Ve, F, cs, cache)] = 1.0      # stage 3: targets and the one solve
    if pr.get('tagHold', 0) > 0:      # (EXPERIMENTAL: the eye build's own lid edge, band and lining are held by their tags, not found again in a height map. The height map's eye opening ends where the lining begins, about 5 mm short of the canthus, so the hold stopped there and the solve moved the inner corner's lid edge by up to 3.9 mm, the corner's floor with it: the kink it put back on the lower lid (19 to 46 degrees) and the lining's creases. John 2026-12-18: find the root cause)
        def _find(o, k_):
            if isinstance(o, dict):
                if k_ in o: return o[k_]
                o = list(o.values())
            if isinstance(o, list):
                for v_ in o:
                    r_ = _find(v_, k_)
                    if r_ is not None: return r_
        E_ = json.load(open(eyes)) if not eyes.endswith('.gz') else fast.load(eyes); nb_ = 0
        for t_ in (_find(E_, 'conj_tag') or []): lid[t_['i0']:t_['i0'] + t_['n']] = 1.0; nb_ += t_['n']
        for t_ in (_find(E_, 'lid_tag') or []): m_ = (t_['lash'] + 1 + int(pr['tagHold'])) * t_['nth']; lid[t_['i0']:t_['i0'] + m_] = 1.0; nb_ += m_
        print('tag hold: %d points held by the eye build\'s tags' % nb_)
    from scipy.interpolate import RegularGridInterpolator as RGI
    xs, ys, Zr = FF.heightmap(Vr, Fr, cs, step=0.5, cache=cache); H = Ve.copy(); H[:, 2] = RGI((ys, xs), np.nan_to_num(Zr, nan=-1e9), bounds_error=False, fill_value=-1e9)(Ve[:, [1, 0]])      # (the hollow's target: the rest head's depth seen from the front, at the same place; on a steep wall the rest surface nearest a point is not under it)
    h = pr['hollow'] * hol[:, None] * (H[:, 2] > -1e8)[:, None]; X = Vg * (1 - h) + H * h
    if pr['midface'] > 0: X = midface(X, F, cs, pr, cache)      # (the cheek's fat under the eye, see midface)
    t = (X - R) * (1 - lid[:, None]) + (Ve - R) * lid[:, None]
    w = 1.0 + pr['hold'] * lid; lam = (pr['scale'] / (2 * np.pi)) ** 4
    zf = RGI((ys, xs), np.nan_to_num(Zr, nan=-1e9), bounds_error=False, fill_value=-1e9, method='nearest')
    xs_e, ys_e, Ze = FF.heightmap(Ve, F, cs, step=0.5, cache=cache); fe = RGI((ys_e, xs_e), np.nan_to_num(Ze, nan=-1e9), bounds_error=False, fill_value=-1e9, method='nearest')(Ve[:, [1, 0]]); front = np.abs(Ve[:, 2] - fe) < 2.0
    if pr['constraints'] > 0: sU, pads, kt, zt, curves = midface_constraints(Ve, F, cs, pr, lid, front, Zr, xs, ys, M); sU *= used; pads *= used; kt *= used
    else: sU = np.zeros(len(R)); pads = np.zeros((0, len(R))); kt = np.zeros(len(R)); zt = np.zeros(len(R)); curves = []
    Hz = H[:, 2]; dH = np.where(Hz > -1e8, Hz - R[:, 2], 0.0); gv = (pads * M * dH).sum(1)
     # (each pad keeps the rest head's volume over the bone: the bone does not move, so the volume's change is the depth's change times the area)
    k = _key(R, F, t, w, lam, sU, pads, kt, zt, gv, pr['goalCut'], _code()) + ('-rs' if fast.backend() == 'rust' else ''); f = os.path.join(cache, 'solve-%s.npz' % k); act_info = {}
    if not os.path.exists(f) and fast.backend() == 'rust':      # (the same solve in Rust: face_rs/src/solve.rs, docs/face/eye-rust-port.md)
        Lr = L.tocsr(); Lr.sort_indices()
        d, mu, hist, nact = fast.FR().face_solve(Lr.indptr.astype(np.int64), Lr.indices.astype(np.int64), Lr.data, M, used.astype(bool), lid.astype(float), w.astype(float), np.ascontiguousarray(t), np.ascontiguousarray(R),
                                                 sU.astype(float), np.ascontiguousarray(pads.reshape(-1, len(R)), float), kt.astype(float), zt.astype(float), gv.astype(float), float(lam), float(pr['goalCut']))
        act_info = dict(active_set_rounds=len(hist), changes=list(hist), ties_active=int(nact), backend='rust'); np.savez(f, d=d, mu=mu)
    if act_info: pass
    elif os.path.exists(f): z_ = np.load(f); d = z_['d']; mu = z_['mu']; act_info = dict(cached=True)
    else:
        u = np.nonzero(used)[0]; Lu = L[u][:, u]; Mu = M[u]; fx = lid[u] > 0.999; fr = ~fx      # (the lids' core is fixed outright: its own move is not smooth, a soft weight let the lid shell slip)
        Bi = lam * Lu.T @ sp.diags(1 / Mu) @ Lu
        A = (sp.diags(Mu * w[u]) + Bi).tocsc(); Aff = A[fr][:, fr].tocsc(); Afc = A[fr][:, fx]; lu = fast.spd(Aff)
        d = t.copy(); tu = t[u]
        for c in range(2): d[u[fr], c] = lu.solve(Mu[fr] * w[u][fr] * tu[fr, c] - Afc @ tu[fx, c])
        # depth: the goals fade out inside the region, the skin is smoothed on its surface there, the ligaments tie it, the pads keep their volume
        sUu = sU[u]; wz = w[u] * (1 - sUu) + pr['goalCut'] * sUu; Rz = R[u, 2]
        bz = Mu * wz * tu[:, 2] - lam * (Lu.T @ ((sUu * (Lu @ Rz)) / Mu))
        C = pads[:, u] * Mu[None, :]; ktu = kt[u] * Mu; ztu = zt[u] - Rz
        act = (ktu > 0) & (Rz + tu[:, 2] > zt[u]); hist = []
        for it in range(8):      # (tension only: a tie acts where the skin would lie further out than its tether)
            Az = (sp.diags(Mu * wz + ktu * act) + Bi).tocsc(); Aff = Az[fr][:, fr].tocsc(); Afc = Az[fr][:, fx]; lz = fast.spd(Aff)
            rhs = (bz + ktu * act * ztu)[fr] - Afc @ tu[fx, 2]; d0 = lz.solve(rhs)
            if len(C):
                Cf = C[:, fr]; Y = lz.solve(Cf.T.copy()); Sm = Cf @ Y; gg = gv - C[:, fx] @ tu[fx, 2]
                mu = np.linalg.solve(Sm, Cf @ d0 - gg); dz = d0 - Y @ mu
            else: mu = np.zeros(0); dz = d0
            dzu = tu[:, 2].copy(); dzu[fr] = dz; new = (ktu > 0) & (Rz + dzu > zt[u] - 1e-3); hist.append(int((new != act).sum()))
            if (new == act).all(): break
            act = new
        d[u, 2] = dzu; act_info = dict(active_set_rounds=len(hist), changes=hist, ties_active=int(act.sum()))
        np.savez(f, d=d, mu=mu)
    T['solve'] = round(time.time() - t0, 1)
    V2 = R + d; V2[~used] = Vg[~used]
    D = json.load(open(goals)); D['nt']['v'] = (V2 / FF.K).ravel().tolist()
    gap = np.linalg.norm(d - t, axis=1)[used]
    info = dict(pr, lam=round(lam, 4), goal_gap_p95_mm=round(float(np.percentile(gap, 95)), 3), goal_gap_max_mm=round(float(gap.max()), 3),
                lid_held_max_mm=round(float(np.linalg.norm(V2 - Ve, axis=1)[used & (lid > 0.99)].max()), 3), seconds=T,
                pad_pressure=[round(float(v), 4) for v in mu], pad_volume_mm3=[round(float(v), 1) for v in gv], ties=act_info)
    if curves: np.savez(os.path.splitext(out)[0] + '.ties.npz', **{'P%d' % i: c_['P'] for i, c_ in enumerate(curves)}, th=curves[0]['th'], sU=sU, pads=pads, kt=kt)
    D.setdefault('info', {})['face_solve'] = info; fast.dump(D, out); print(json.dumps(info))


if __name__ == '__main__':
    main(sys.argv[1:])
