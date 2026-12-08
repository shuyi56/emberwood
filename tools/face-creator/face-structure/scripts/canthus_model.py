"""The inner eye corner modelled as a control cage for Blender (John 2026-12-08: "Model that area properly in blender so
it can be warped"), and seated in depth on the face creator's own lid bed.

Why the depth. Measured on the built Reference head, the corner's skin stood 1.8 mm in FRONT of the cornea's apex and
the creator's caruncle lay 8 to 10 mm behind the lids, a thin blade in a pit. Section cuts of the sculpt show the cause:
its lids do not wrap the eyeball toward the nose. Over the pupil the lid margins stand 2.6 mm (upper) and 0.9 mm (lower)
off the creator's lid bed plus a margin's thickness; at x 24 mm they stand 4.2 and 3.6 mm off it, and at the corner 7.7
and 7.2 mm. The bed is orbitBed in the creator: the ball (radius 12 mm), and past where the lid leaves it a straight
sling to the canthal anchors (canthus_med_fwd 2.5 mm), with a lid margin 2.0 mm thick (ORBIT_LIFE margin_t; the lid
margin is about 2 mm wide). It is also what the creator's eye warp keeps each point's height over, and what the creator's
globe, caruncle and floor are built on, so a corner seated on it is carried correctly onto every face. No published
figure for the medial canthus's depth behind the corneal apex was found (searched 2026-12-08: Farkas, Stephan and
Davidson 2008, 3D stereophotogrammetry papers), so the seat below is derived from the creator's geometry and is
EXPERIMENTAL: the margins keep the stand-off they have over the pupil from x 27 outward and ease onto the bed itself
at the corner (CORNER_STANDOFF 0), which puts the corner's skin 6.1 mm behind the apex with the caruncle at the margin's
back edge. (Round 1 kept the pupil's stand-off to the corner, 4.4 mm behind the apex: section cuts of the built head still
showed the margins 5 to 7 mm in front of the ball at x 20.)

    hollow(...)  -> the seat as a depth change over the front view (0 over the pupil, about -7.6 mm at the corner,
                    easing out over R mm of skin round the outline), applied to the eye piece, the grid and the cage
    cage(...)    -> the control cage: rings round the outline (floor, the margin's back edge, the margin's front edge,
                    three rings of skin), spokes along each lid and a fan round the corner, creased margin edges
    join(...)    -> the subdivided patch from Blender (or the cage itself) set into the hole in the eye piece
"""
import json
import numpy as np

MT = 2.0            # the lid margin's thickness, mm (the creator's margin_t)
R = 8.5             # the seat eases out over this much skin round the outline, mm
CORNER_STANDOFF = 0.0   # the margins' height over the bed plus a margin's thickness at the corner, mm: on the bed
XR = (27.0, 31.0)   # and along the lids from x 27 to nothing at the globe's axis, x 31
CS = 0.9            # cage spacing along the lids, mm (one subdivision level halves it)
RINGS = (0.0, 0.4, 0.8, 1.2)    # skin rings, mm out from the outline; the first is the margin's front edge (the eye piece ends 1.9 mm from the corner on the nose side, so the cage stays inside that)
INSET = 0.3         # the margin's back edge, mm inside the outline in the front view (the wall leans, so it projects)
FLOOR_GAP = 0.7     # the opening's floor this far behind the creator's caruncle floor, mm, so the caruncle shows in the corner
XEND = 1.0          # the cage ends this far short of X0 toward the nose
HOLE = 0.6          # the hole in the eye piece reaches this far past the cage's outer ring
NFAN = 5            # spokes round the corner
CREASE_FRONT, CREASE_BACK = 0.7, 0.5


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _lines(G):
    xE, zE, X0 = G['xE'], G['zE'], G['X0']
    return (lambda a: G['zu0'] - G['SU'] * (X0 - a)), (lambda a: G['zl0'] + G['SL'] * (X0 - a))


def outline_dist(G, ax, z):
    """distance outside the new outline in the front view (0 inside), nose side of X0"""
    zu, zl = _lines(G); xE, zE = G['xE'], G['zE']; ax = np.asarray(ax, float); z = np.asarray(z, float)
    du = (z - zu(ax)) * np.cos(G['au']); dl = (zl(ax) - z) * np.cos(G['al'])
    # past the corner along either line the nearest point is the corner itself
    tu = (ax - xE) * np.cos(G['au']) + (z - zE) * np.sin(G['au']); tl = (ax - xE) * np.cos(G['al']) - (z - zE) * np.sin(G['al'])
    r = np.hypot(ax - xE, z - zE)
    d_u = np.where(tu > 0, np.abs(du), r); d_l = np.where(tl > 0, np.abs(dl), r)
    inside = (du < 0) & (dl < 0) & (ax > xE)
    return np.where(inside, 0.0, np.minimum(d_u, d_l))


def hollow(design, G, look, walls_at, bedfile, apex):
    from scipy.interpolate import RegularGridInterpolator as RGI
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import cKDTree
    B = json.load(open(bedfile)); bx, bz = np.array(B['xs']), np.array(B['zs'])
    bedf = RGI((bz, bx), np.array(B['bed']).reshape(len(bz), len(bx)), bounds_error=False, fill_value=None)
    GX, GZ = 31.0, 47.2      # the globe's axis in the sculpt's frame (retopo.py)
    xE, X0 = G['xE'], G['X0']; zu_, zl_ = _lines(G)
    xa = np.arange(xE, XR[1] + 0.26, 0.25); zu = np.zeros(len(xa)); zl = np.zeros(len(xa)); lu = np.zeros(len(xa)); ll = np.zeros(len(xa))
    for k, x in enumerate(xa):
        if x < X0:
            zu[k], zl[k] = zu_(x), zl_(x)
            lu[k] = design(np.array([x]), np.array([zu[k] + 0.3]))[0][0]; ll[k] = design(np.array([x]), np.array([zl[k] - 0.3]))[0][0]
        else:
            zu[k], _, zl[k], _, _ = walls_at(x)
            lu[k] = np.nanmax([look(np.array([x]), np.array([zu[k] + o]))[0] for o in (0.3, 0.5, 0.8)]); ll[k] = np.nanmax([look(np.array([x]), np.array([zl[k] - o]))[0] for o in (0.3, 0.5, 0.8)])
    lat = xa >= X0; zu[lat] = gaussian_filter1d(zu[lat], 2); zl[lat] = gaussian_filter1d(zl[lat], 2)
    bed_u = bedf(np.stack([zu - GZ, xa - GX], 1)) + apex; bed_l = bedf(np.stack([zl - GZ, xa - GX], 1)) + apex
    pu, pl = lu - bed_u - MT, ll - bed_l - MT      # (each margin's stand-off over the bed)
    ctr = xa >= XR[1] - 1.0; Pu, Pl = float(np.median(pu[ctr])), float(np.median(pl[ctr])); Pm = 0.5 * (Pu + Pl)
    # (round 2, from the section cuts of the built head: with the pupil's stand-off kept to the corner the lid margins still
    # stood 5 to 7 mm in front of the ball at x 20 and the gap showed from the nose side. The lids lie ON the bed, so the
    # stand-off now eases from the pupil's own, at x 27, to CORNER_STANDOFF at the corner)
    w = sm(xE, XR[0], xa); fade = sm(XR[1], XR[0], xa); Pm = CORNER_STANDOFF
    du = -np.maximum(0, pu - (Pm + (Pu - Pm) * w)) * fade; dl = -np.maximum(0, pl - (Pm + (Pl - Pm) * w)) * fade
    du[0] = dl[0] = 0.5 * (du[0] + dl[0])
    du = gaussian_filter1d(du, 3, mode='nearest'); dl = gaussian_filter1d(dl, 3, mode='nearest'); du[0] = dl[0] = 0.5 * (du[0] + dl[0])
    # dense outline samples for the nearest-point look-up
    xd = np.arange(xE, xa[-1], 0.05)
    S = np.vstack([np.stack([xd, np.interp(xd, xa, zu)], 1), np.stack([xd, np.interp(xd, xa, zl)], 1)])
    Sv = np.concatenate([np.interp(xd, xa, du), np.interp(xd, xa, dl)]); tree = cKDTree(S)

    def H(ax, z):
        ax = np.asarray(ax, float); z = np.asarray(z, float)
        zuq, zlq = np.interp(ax, xa, zu), np.interp(ax, xa, zl); inside = (ax > xE) & (ax < xa[-1]) & (z < zuq) & (z > zlq)
        t = np.clip((z - zlq) / np.maximum(zuq - zlq, 1e-6), 0, 1); hin = np.interp(ax, xa, dl) * (1 - t) + np.interp(ax, xa, du) * t
        d, i = tree.query(np.stack([ax, z], 1)); hout = Sv[i] * (1 - sm(0, R, d))
        return np.where(inside, hin, hout)
    flf = RGI((bz, bx), np.array(B['floor']).reshape(len(bz), len(bx)), bounds_error=False, fill_value=None)
    H.floor = lambda ax, z: flf(np.stack([np.asarray(z, float) - GZ, np.asarray(ax, float) - GX], 1)) + apex - FLOOR_GAP      # (behind the floor the creator's caruncle lies on)
    info = dict(standoff_pupil=[round(Pu, 2), round(Pl, 2)], standoff_corner_before=[round(float(pu[0]), 2), round(float(pl[0]), 2)],
                seat_corner=round(float(du[0]), 2), seat_X0=[round(float(np.interp(X0, xa, du)), 2), round(float(np.interp(X0, xa, dl)), 2)],
                corner_skin_behind_apex=round(float(apex - (0.5 * (lu[0] + ll[0]) + du[0])), 2))
    return H, info


def cage(design, G):
    """The control cage for one eye (the +x side; the other is its mirror), sculpt mm (x, up, forward)."""
    xE, zE, X0 = G['xE'], G['zE'], G['X0']; zu, zl = _lines(G); au, al = G['au'], G['al']
    n = int(round((X0 - XEND - xE) / CS)); st = xE + (X0 - XEND - xE) * np.arange(1, n + 1) / n
    nu = np.array([-np.sin(au), np.cos(au)]); nl = np.array([-np.sin(al), -np.cos(al)])
    a0, a1 = np.arctan2(nu[1], nu[0]), np.arctan2(nl[1], nl[0]) + 2 * np.pi      # (the fan sweeps from the upper lid's normal round the nose side to the lower's)
    fan = [np.array([np.cos(a), np.sin(a)]) for a in np.linspace(a0, a1, NFAN)]
    V = []; add = lambda p, f: (V.append((float(p[0]), float(p[1]), float(f))), len(V) - 1)[1]
    sk = lambda p: float(design(np.array([p[0]]), np.array([p[1]]))[0][0])
    fl = lambda p: float(design(np.array([p[0]]), np.array([p[1]]))[1][0])
    E = np.array([xE, zE]); fE = sk(E + 0.1 * fan[NFAN // 2]); iE = add(E, fE)
    cols = []      # each: the skin ring indices from the front edge out
    for i in range(n, 0, -1):
        p = np.array([st[i - 1], zu(st[i - 1])]); cols.append(('u', i, [add(p + r * nu, sk(p + max(r, 0.15) * nu)) for r in RINGS]))
    for k, d in enumerate(fan):
        cols.append(('f', k, [iE] + [add(E + r * d, sk(E + r * d)) for r in RINGS[1:]]))
    for i in range(1, n + 1):
        p = np.array([st[i - 1], zl(st[i - 1])]); cols.append(('l', i, [add(p + r * nl, sk(p + max(r, 0.15) * nl)) for r in RINGS]))
    F = []
    for a, b in zip(cols[:-1], cols[1:]):
        for k in range(len(RINGS) - 1):
            q = [a[2][k], b[2][k], b[2][k + 1], a[2][k + 1]]; q = [v for j, v in enumerate(q) if v not in q[:j]]; F.append(q)
    # inside: the margin's back edge and the floor's middle line
    bis = np.array([np.cos(0.5 * (au - al)), np.sin(0.5 * (au - al))])      # (the corner's bisector, toward the temple)
    post = {}; deep = {}; mid = {}
    flo = lambda q, f0: min(fl(q), f0 - MT - 0.5)
    for i in range(1, n + 1):
        x = st[i - 1]; hw = 0.5 * (zu(x) - zl(x)) * np.cos(0.5 * (au + al))
        for key, p, nrm in (('u', np.array([x, zu(x)]), nu), ('l', np.array([x, zl(x)]), nl)):
            c = [c_ for c_ in cols if c_[0] == key and c_[1] == i][0]; f0 = V[c[2][0]][2]
            q = p - min(INSET, 0.3 * hw) * nrm; post[(key, i)] = add(q, f0 - MT)
            q = p - min(INSET + 0.2, 0.55 * hw) * nrm; deep[(key, i)] = add(q, flo(q, f0))      # (the wall carried straight back to the floor)
        m = np.array([x, 0.5 * (zu(x) + zl(x))]); mid[i] = add(m, min(V[deep[('u', i)]][2], V[deep[('l', i)]][2]))
    iPt = add(E + 0.25 * bis, fE - MT); iDt = add(E + 0.45 * bis, flo(E + 0.45 * bis, fE))
    colu = {c[1]: c[2] for c in cols if c[0] == 'u'}; coll = {c[1]: c[2] for c in cols if c[0] == 'l'}
    for i in range(1, n):
        F.append([colu[i + 1][0], colu[i][0], post[('u', i)], post[('u', i + 1)]]); F.append([coll[i][0], coll[i + 1][0], post[('l', i + 1)], post[('l', i)]])
        F.append([post[('u', i + 1)], post[('u', i)], deep[('u', i)], deep[('u', i + 1)]]); F.append([post[('l', i)], post[('l', i + 1)], deep[('l', i + 1)], deep[('l', i)]])
        F.append([deep[('u', i + 1)], deep[('u', i)], mid[i], mid[i + 1]]); F.append([deep[('l', i)], deep[('l', i + 1)], mid[i + 1], mid[i]])
    F.append([colu[1][0], iE, iPt, post[('u', 1)]]); F.append([iE, coll[1][0], post[('l', 1)], iPt])
    F.append([post[('u', 1)], iPt, iDt, deep[('u', 1)]]); F.append([iPt, post[('l', 1)], deep[('l', 1)], iDt])
    F.append([deep[('u', 1)], iDt, mid[1]]); F.append([iDt, deep[('l', 1)], mid[1]])
    Va = np.array(V)      # (every face wound the same way in the front view)
    def area(f): p = Va[f][:, :2]; return 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    F = [f if area(f) > 0 else f[::-1] for f in F]
    front = [colu[i][0] for i in range(n, 0, -1)] + [iE] + [coll[i][0] for i in range(1, n + 1)]
    back = [post[('u', i)] for i in range(n, 0, -1)] + [iPt] + [post[('l', i)] for i in range(1, n + 1)]
    crease = [[a, b, CREASE_FRONT] for a, b in zip(front[:-1], front[1:])] + [[a, b, CREASE_BACK] for a, b in zip(back[:-1], back[1:])]
    return dict(V=[list(v) for v in V], F=F, crease=crease, vcrease=[[iE, 1.0], [iPt, 1.0]], frame='sculpt mm: x from the midline, z up from the subnasale, forward; +x eye',
                rings=list(RINGS), stations=[float(x) for x in st], corner=[float(xE), float(zE), fE])


def _loop(F):
    """the one boundary loop of a face list (ordered vertex indices)"""
    from collections import Counter
    ec = Counter(); nx = {}
    for f in F:
        for a, b in zip(f, list(f[1:]) + [f[0]]): ec[(min(a, b), max(a, b))] += 1
    for f in F:
        for a, b in zip(f, list(f[1:]) + [f[0]]):
            if ec[(min(a, b), max(a, b))] == 1: nx.setdefault(a, []).append(b)
    s0 = next(iter(nx)); L = [s0]; k = nx[s0][0]
    while k != s0 and len(L) < 100000: L.append(k); k = nx[k][0]
    assert len(L) == len(nx), 'the patch has more than one boundary loop (%d of %d)' % (len(L), len(nx))
    return L


def join(P, rimL, side, M, old_sign, enforce):
    """The patch (Blender's subdivided one if given, else the cage itself) set into the hole whose rim is rimL: the band
    between the rim and the patch's own boundary is triangulated in the front view (Delaunay, both loops constrained)."""
    from scipy.spatial import Delaunay
    from matplotlib.path import Path
    src = M['cage']
    if M.get('patch'):
        src = json.load(open(M['patch']))
    PV = np.array(src['V'], float); PF = [list(f) for f in src['F']]
    # consistent winding in the front view (x, z)
    def area(f): p = PV[f][:, :2]; return 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    PF = [f if area(f) > 0 else f[::-1] for f in PF]
    Bl = _loop(PF); BP = PV[Bl][:, :2]; RP = np.stack([np.abs(P[rimL, 0]), P[rimL, 1]], 1)
    rim = Path(RP); pat = Path(BP); outside = int((~rim.contains_points(BP)).sum())
    allp = np.vstack([RP, BP]); nR, nB = len(RP), len(BP)
    cons = [(k, (k + 1) % nR) for k in range(nR)] + [(nR + k, nR + (k + 1) % nB) for k in range(nB)]
    S = enforce(Delaunay(allp).simplices.copy(), allp, cons); C = allp[S].mean(1)
    S = S[rim.contains_points(C) & ~pat.contains_points(C)]
    es = set()
    for a, b, c in S: es.update({(min(a, b), max(a, b)), (min(b, c), max(b, c)), (min(c, a), max(c, a))})
    miss = [c for c in cons if (min(c), max(c)) not in es]
    # (where the rim climbs a lid's wall it folds over itself in the front view and the band can miss a rim edge: closed
    # with the rim's own next point, or with the one point both ends already share, as remesh does)
    ms = set(c[0] for c in miss if c[0] < nR); add = []
    for k in sorted(ms):
        k1, k2 = (k + 1) % nR, (k + 2) % nR
        if k1 in ms: add.append([k, k1, k2]); continue
        na = set(S[(S == k).any(1)].ravel()); nb = set(S[(S == k1).any(1)].ravel()); com = (na & nb) - {k, k1}
        if com: add.append([k, k1, min(com, key=lambda v: np.hypot(*(allp[v] - 0.5 * (allp[k] + allp[k1]))))])
    if add: S = np.vstack([S, np.array(add)])
    left = len(miss) - len(add)
    if __import__('os').environ.get('CANTHUS_DEBUG'): np.savez('/tmp/wf/blend/join_%d.npz' % side, RP=RP, BP=BP, allp=allp, S=S, miss=np.array(miss).reshape(-1, 2), PV=PV)
    base = len(P); NP = PV[:, [0, 1, 2]].copy(); NP[:, 0] *= side      # (cage: x, z up, forward, as the piece's own points)
    idx = np.concatenate([np.array(rimL), base + np.array(Bl)]); Fb = idx[S]
    tris = []
    for f in PF:
        if len(f) == 3: tris.append(f)
        elif len(f) == 4:
            d02 = np.linalg.norm(PV[f[0]] - PV[f[2]]); d13 = np.linalg.norm(PV[f[1]] - PV[f[3]])
            tris += [[f[0], f[1], f[2]], [f[0], f[2], f[3]]] if d02 <= d13 else [[f[0], f[1], f[3]], [f[1], f[2], f[3]]]
        else: tris += [[f[0], f[k], f[k + 1]] for k in range(1, len(f) - 1)]
    Fp = base + np.array(tris); Fall = np.vstack([Fb, Fp]); P2 = np.vstack([P, NP])
    a, b, c = P2[Fall[:, 0]], P2[Fall[:, 1]], P2[Fall[:, 2]]
    ws = np.sign((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
    Fall = np.where((ws != old_sign)[:, None], Fall[:, [0, 2, 1]], Fall)
    print('    side %+d: patch %d points, %d faces (%s); band %d triangles; boundary points outside the rim %d; loop edges missing %d, closed %d; faces edge-on %d'
          % (side, len(PV), len(tris), 'Blender' if M.get('patch') else 'cage only', len(Fb), outside, len(miss), len(add), int((ws == 0).sum())))
    M.setdefault('npatch', {})[side] = len(tris)
    return P2, Fall
