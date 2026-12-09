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
import hashlib
import json
import os
import numpy as np

MT = 2.0            # the lid margin's thickness, mm (the creator's margin_t)
R = 8.5             # the seat eases out over this much skin round the outline, mm
CORNER_STANDOFF = 0.0   # the margins' height over the bed plus a margin's thickness at the corner, mm: on the bed
XR = (27.0, 31.0)   # and along the lids from x 27 to nothing at the globe's axis, x 31
CS = 0.9            # cage spacing along the lids, mm (one subdivision level halves it)
RINGS = (0.0, 0.4, 0.8, 1.2)    # skin rings, mm out from the outline; the first is the margin's front edge (the eye piece ends 1.9 mm from the corner on the nose side, so the cage stays inside that)
INSET = 0.3         # the margin's back edge, mm inside the outline in the front view (the wall leans, so it projects)
FLOOR_GAP = 1.6     # the opening's floor this far behind the creator's caruncle floor, mm, so the caruncle sheet shows from its body to the ball (the plica); 0.7 was lost in the subdivision and the floor showed as a wedge (John 2026-12-08). EXPERIMENTAL
XEND = 1.0          # the cage ends this far short of X0 toward the nose
HOLE = 0.6          # the hole in the eye piece reaches this far past the cage's outer ring
NFAN = 5            # spokes round the corner
LID_GEOM = True     # the lids modelled as new cage geometry past the margin: tarsal band on the shell, fold, join (John 2026-12-08)
LID_RINGS = (1.0, 0.8, 0.63, 0.48, 0.33, 0.2, 0.1, 0.04)   # ring distances as fractions of the room to the piece's edge, outermost first
LID_SHELL = False   # the lid-shell press below; off: pushing the old mesh 4 to 8 mm tore it (rejection 583). EXPERIMENTAL
LID_T = 1.6         # the lid's skin over the ball, mm: tarsus ~1.0 + skin and orbicularis 0.62 (UBM, PubMed 26914446)
CREASE_U = 9.0      # upper crease, mm of arc above the margin: 8 to 10 in women (PMC5587258). Used by the LID_SHELL press only
PLATFORM_U = 3.9    # the upper lid that shows on the ball, margin to fold, mm at the centre: tarsal platform show 3.9 in women
                    # (Wisconsin 2021); the fold hides the rest of the 10.6 mm tarsus. Per face later
PLATFORM_TAPER = (0.58, 0.74)   # the band at the inner and outer ends, of its centre: the tarsus 6.2 and 7.8 against 10.6 mm (Springer 2018, 50 lids)
PUNCTUM = (6.5, 6.0)   # the puncta from the inner corner, upper and lower, mm: no tarsus medial of them (EyeWiki, canalicular laceration)
PUNCTUM_EASE = 4.0     # the band comes in over this much lid lateral of the punctum, mm. EXPERIMENTAL
FOLD_GEOM = 2.0     # the fold rises from the band's top to the skin's own depth over this much height, mm. EXPERIMENTAL
FOLD_U = 5.0        # from the crease the skin rises to its own depth over this much height, mm (the fold). EXPERIMENTAL
TARSUS_L = 4.5      # lower tarsus height, mm (standard anatomy, 4 to 5)
FOLD_L = 4.0        # the lower lid eases into the cheek over this much, mm. EXPERIMENTAL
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

    def H(ax, z, s0=None):
        # (s0: the surface's own forward depth at the points, where known; the re-cut's raster covers the eye piece only)
        ax = np.asarray(ax, float); z = np.asarray(z, float)
        zuq, zlq = np.interp(ax, xa, zu), np.interp(ax, xa, zl); inside = (ax > xE) & (ax < xa[-1]) & (z < zuq) & (z > zlq)
        t = np.clip((z - zlq) / np.maximum(zuq - zlq, 1e-6), 0, 1); hin = np.interp(ax, xa, dl) * (1 - t) + np.interp(ax, xa, du) * t
        d, i = tree.query(np.stack([ax, z], 1)); hout = Sv[i] * (1 - sm(0, R, d))
        h = np.where(inside, hin, hout)
        return h + lid_shell(ax, z, h, inside, s0) if LID_SHELL else h
    # (round 4, John 2026-12-08 "what's wrong with the eyeball and the fleshy part": section cuts showed the upper lid as a
    # flat shelf, its skin 4 to 8 mm in front of the ball 5 to 7 mm above the pupil, the lower lid a 3 mm ledge. A lid is a
    # shell on the globe: tarsus about 1 mm plus skin and orbicularis 0.6 mm (UBM, PubMed 26914446) over the ball up to the
    # crease, 8 to 10 mm above the margin in women (PMC5587258), lower tarsus about 4.5 mm. The skin is pressed back (never
    # pulled forward) onto that shell, measured as arc length over it from the margin, and eased out above the crease)
    U_, L_ = lid_lines(G, walls_at); XLc = XL_CORNER[0]; gfc = apex - 12.0
    def surf0(ax, z):
        return np.where(ax < X0 - 0.5, design(ax, z)[0], look(np.clip(ax, 0, 60), z))
    def lid_shell(ax, z, h, inside, s00=None):
        # (round 4b: blending weights toward the shell made a ceiling at the crease, because the sphere turns back fast
        # there. Past the crease the target is no longer the shell: it runs from the shell's depth at the crease to the
        # skin's own depth, so the fold above the crease slopes up to the brow)
        rho = np.sqrt(np.maximum((12.0 + LID_T) ** 2 - (ax - GX) ** 2, 1.0)); zr = z - GZ
        e = np.arcsin(np.clip(zr / rho, -1, 1)); eu = np.arcsin(np.clip((U_(ax) - GZ) / rho, -1, 1)); el = np.arcsin(np.clip((L_(ax) - GZ) / rho, -1, 1))
        su, sl = rho * (e - eu), rho * (el - e)
        ec = np.minimum(eu + CREASE_U / rho, np.pi / 2); el2 = np.maximum(el - TARSUS_L / rho, -np.pi / 2)
        sh = gfc + np.sqrt(np.maximum(rho ** 2 - zr ** 2, 0)); shu = gfc + rho * np.cos(ec); shl = gfc + rho * np.cos(el2)
        # (round 4c: past the crease the fold rises by height in the front view, not by arc, which stops at the shell's top;
        # and only where the shell's slice is wide enough to carry a tarsus: toward the corners the slice of the sphere
        # shrinks to nothing, so the press fades out over slice radii 7 to 4 mm, |x - 31| 11.6 to 13 mm)
        zcu = GZ + rho * np.sin(ec); zcl = GZ + rho * np.sin(el2)
        up = su >= 0; lo = (sl >= 0) & ~up; inu = up & (su < CREASE_U) & (zr < rho); inl = lo & (sl < TARSUS_L) & (zr > -rho)
        tu = np.where(inu, 0.0, sm(zcu, zcu + FOLD_U, z)); tl = np.where(inl, 0.0, sm(zcl, zcl - FOLD_L, z))
        wx = sm(4.0, 7.0, rho) * sm(xE, xE + 3.0, ax) * sm(XLc, XLc - 3.0, ax) * ~inside
        m = (up & (tu < 1) | lo & (tl < 1)) & (wx > 1e-4); out = np.zeros_like(h)
        if m.any():
            s0 = (surf0(ax[m], z[m]) if s00 is None else np.asarray(s00, float)[m]) + h[m]
            tgt = np.where(up[m], np.where(inu[m], sh[m], shu[m] + (s0 - shu[m]) * tu[m]),
                           np.where(inl[m], sh[m], shl[m] + (s0 - shl[m]) * tl[m]))
            out[m] = np.nan_to_num(wx[m] * np.minimum(0.0, tgt - s0))
        return out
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
    M0 = M
    """The patch (Blender's subdivided one if given, else the cage itself) set into the hole whose rim is rimL: the band
    between the rim and the patch's own boundary is zipped in 3D."""
    from scipy.spatial import Delaunay
    from matplotlib.path import Path
    import hashlib
    src = M['cage']; ck = hashlib.sha1(json.dumps(M['cage']).encode()).hexdigest()[:12]; use = False
    if M.get('patch'):
        pj = json.load(open(M['patch'])); use = pj.get('cage_key') == ck
        if use: src = pj
        else: print('    side %+d: the Blender patch is for another cage (%s, this one %s): the cage stands in' % (side, pj.get('cage_key'), ck))
    M = dict(M, patch=M.get('patch') if use else None)
    PV = np.array(src['V'], float); PF = [list(f) for f in src['F']]
    # (Blender's faces come with one consistent winding, recalc_face_normals: kept as they are, so the lid walls, which
    # stand edge-on in the front view, are not turned by a front-view test; the whole patch is turned once at the end)
    def area(f): p = PV[f][:, :2]; return 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    if not M.get('patch'): PF = [f if area(f) > 0 else f[::-1] for f in PF]
    Bl = _loop(PF); BP = PV[Bl][:, :2]; RP = np.stack([np.abs(P[rimL, 0]), P[rimL, 1]], 1)
    rim = Path(RP); outside = int((~rim.contains_points(BP)).sum())
    # the band between the hole's rim and the patch's boundary: zipped in 3D (patches.zipper, the shorter diagonal each
    # step), not triangulated in the front view, where the lid walls fold over themselves and the band made shelves
    sa = lambda Q: 0.5 * np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1])
    rimL = list(rimL)
    if np.sign(sa(RP)) != np.sign(sa(BP)): rimL = rimL[::-1]; RP = RP[::-1]
    nR, nB = len(rimL), len(Bl); miss = []; add = []
    R3 = np.stack([np.abs(P[rimL, 0]), P[rimL, 1], P[rimL, 2]], 1); B3 = PV[Bl]
    import patches as PA_
    Z = PA_.zipper(list(range(nR)), list(range(nR, nR + nB)), R3, B3)
    S = np.array(Z)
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
    # (each block, band and patch, keeps its own consistent winding and is turned as a whole to match the piece's faces,
    # by the sign most of its faces show in the front view)
    nb_ = len(Fb); out_ = []
    for blk, w_ in ((Fall[:nb_], ws[:nb_]), (Fall[nb_:], ws[nb_:])):
        out_.append(blk[:, [0, 2, 1]] if np.sign(np.sum(np.sign(w_))) != old_sign else blk)
    Fall = np.vstack(out_)
    print('    side %+d: patch %d points, %d faces (%s); band %d triangles; boundary points outside the rim %d; loop edges missing %d, closed %d; faces edge-on %d'
          % (side, len(PV), len(tris), 'Blender' if M.get('patch') else 'cage only', len(Fb), outside, len(miss), len(add), int((ws == 0).sum())))
    M0.setdefault('npatch', {})[side] = len(tris)
    return P2, Fall


# ---- the whole opening (John 2026-12-08, "Rebuild the cage on the face's edge"): every join that crossed the lid walls
# folded in the front view (shelves, hidden walls, a hole at x 24), so the cage now runs right round the opening and the
# eye piece is cut and joined out on plain, single-valued skin, SKIN_OUT mm beyond the lid margins.
SKIN = (2.6, 1.8, 1.1, 0.5)   # skin rings, mm out from the margin's front edge (outermost first; the outermost is the join)
XL_CORNER = (43.0, 45.6)      # the outer corner (sculpt mm): the base lid line's outer corner, x 42.15 where the ball shows
                              # (eye_opening.py), 0.85 mm on to the skin's own corner; the fissure is then 27.3 mm against
                              # 26.7 at age 25 (van den Bosch 1999). EXPERIMENTAL
STEP_X = 1.0                  # stations along the lids, mm
NFLOOR = 3                    # rows across the floor between the two lids' fornices
NFAN_L = 4                    # skin rays round the outer corner


def lid_lines(G, walls_fn):
    """the margins' front edges, upper and lower, as functions of x from the inner corner to the outer: the re-cut's own
    lines up to X0, the sculpt's measured margins past it (steepest drop, smoothed), eased into the outer corner"""
    from scipy.ndimage import gaussian_filter1d
    zu_, zl_ = _lines(G); xE, X0 = G['xE'], G['X0']; XLc, ZLc = XL_CORNER
    xm = np.arange(X0, XLc - 0.99, 0.5); W = np.array([walls_fn(x)[:3:2] for x in xm])
    zu_m, zl_m = gaussian_filter1d(W[:, 0], 1.5, mode='nearest'), gaussian_filter1d(W[:, 1], 1.5, mode='nearest')
    zu_m[0], zl_m[0] = zu_(X0), zl_(X0)
    def U(x):
        x = np.asarray(x, float); base = np.where(x < X0, zu_(x), np.interp(x, xm, zu_m))
        w = sm(XLc - 4.0, XLc, x); return base * (1 - w) + (ZLc + (np.interp(XLc - 4.0, xm, zu_m) - ZLc) * (XLc - x) / 4.0) * w
    def L(x):
        x = np.asarray(x, float); base = np.where(x < X0, zl_(x), np.interp(x, xm, zl_m))
        w = sm(XLc - 4.0, XLc, x); return base * (1 - w) + (ZLc + (np.interp(XLc - 4.0, xm, zl_m) - ZLc) * (XLc - x) / 4.0) * w
    return U, L


def cage_full(design, G, look, walls_fn, Hf, globe):
    """The control cage for the whole opening of one eye (+x), sculpt mm (x, up, forward). Columns at STEP_X along the
    lids; in each, from the upper skin to the lower: skin rings, the margin's front edge, its back edge (MT behind), the
    lid's back face on the ball, the fornix (2 mm into the ball), NFLOOR rows of floor, and the same up the lower lid.
    Both corners close with fans: the margins meet in one point and the inside in one point behind it."""
    gx, gz, gf, gr = globe; xE, zE, X0 = G['xE'], G['zE'], G['X0']; XLc, ZLc = XL_CORNER
    U, L = lid_lines(G, walls_fn)
    ball = lambda x, z: gf + np.sqrt(np.maximum(gr * gr - (x - gx) ** 2 - (z - gz) ** 2, 0))
    inball = lambda x, z: (x - gx) ** 2 + (z - gz) ** 2 < (gr - 0.8) ** 2
    def skin(x, z):      # the skin outside the margins, seated
        x = np.atleast_1d(np.asarray(x, float)); z = np.atleast_1d(np.asarray(z, float))
        a = design(x, z)[0]; b = look(np.clip(x, 0, 60), z) + Hf(x, z)
        return float(np.where(x < X0 - 0.5, a, b)[0])
    def floor_at(x, z):
        f = float(Hf.floor(np.array([x]), np.array([z]))[0])
        return min(f, float(ball(x, z)) - 2.5) if inball(x, z) else f
    import os
    eu_, ed_ = [float(v) for v in os.environ.get('EYE_AXES', '16,13').split(',')]
    cset = np.linspace(SKIN[0], SKIN[-1], len(LID_RINGS)) if LID_GEOM else np.array(SKIN)      # (rings at the corners)
    def ring_dists(x, top):
        if not LID_GEOM: return np.array(SKIN)
        e = np.sqrt(max(1 - ((x - 30.5) / 18.5) ** 2, 0)); edge = 46.5 + eu_ * e if top else 46.5 - ed_ * e      # (the eye piece's edge, patches.py)
        room = (edge - float(U(x))) if top else (float(L(x)) - edge); D = max(room - 1.2, SKIN[0])
        wc = float(sm(xE, xE + 6.0, x) * sm(XLc, XLc - 6.0, x)); return cset * (1 - wc) + D * np.array(LID_RINGS) * wc
    Rs = gr + LID_T
    def lid_skin(p, n, r, top, outer, r_out):
        # the lid's own surface at the front-view point p + r n: a band on a shell LID_T over the ball, from the margin to
        # the fold (PLATFORM_U of arc above the upper margin, tapering to the ends; TARSUS_L below the lower), then the fold
        # rising to the skin's own depth over FOLD_GEOM (FOLD_L) of height. The fold is finished before the outermost
        # ring, which is the skin itself (the join): a press still on at the join left a ragged ledge there (round 5)
        q = p + r * n; s0 = skin(*q)
        if not LID_GEOM or outer or not np.isfinite(s0): return s0
        rho = np.sqrt(max(Rs * Rs - (q[0] - gx) ** 2, 1.0)); zr = q[1] - gz; zo = (p + r_out * n)[1]
        e = np.arcsin(np.clip(zr / rho, -1, 1)); em = np.arcsin(np.clip((p[1] - gz) / rho, -1, 1))
        if top:
            band = PLATFORM_U * float(np.interp(q[0], [xE, gx, XLc], [PLATFORM_TAPER[0], 1.0, PLATFORM_TAPER[1]]))
            zc = min(gz + rho * np.sin(min(em + band / rho, np.pi / 2)), p[1] + 0.5 * (zo - p[1])); ze = max(min(zc + FOLD_GEOM, zo - 0.3), zc + 0.2)
            t = float(sm(zc, ze, q[1])) if q[1] > zc else 0.0
        else:
            zc = max(gz + rho * np.sin(max(em - TARSUS_L / rho, -np.pi / 2)), p[1] + 0.5 * (zo - p[1])); ze = min(max(zc - FOLD_L, zo + 0.3), zc - 0.2)
            t = float(sm(zc, ze, q[1])) if q[1] < zc else 0.0
        zrc = np.clip(zc - gz, -rho, rho)
        sh = gf + np.sqrt(max(rho * rho - zr * zr, 0)) if t == 0.0 and abs(zr) < rho else gf + np.sqrt(rho * rho - zrc * zrc)
        tgt = sh + (s0 - sh) * t; w = float(sm(4.0, 7.0, rho))
        # (round 6, John 2026-12-08 "what's wrong there": carried to the inner corner the band dug a 2 mm trench beside the
        # nose, the shell being far behind the skin where the ball turns away. The tarsus ends at the punctum, PUNCTUM mm
        # from the corner; medial of it the lid leaves the ball and runs to the corner, so the band starts there)
        pun = PUNCTUM[0] if top else PUNCTUM[1]; w *= float(sm(xE + pun, xE + pun + PUNCTUM_EASE, q[0]))
        return s0 + w * min(0.0, tgt - s0)
    def normal(F, x, top):      # the front-view normal out of the opening at x on a lid line
        e = 0.05; t = np.array([1.0, (F(x + e) - F(x - e)) / (2 * e)]); t /= np.linalg.norm(t); n = np.array([-t[1], t[0]])
        return n if top else -n
    nst = int(round((XLc - xE) / STEP_X)); xs_ = xE + (XLc - xE) * np.arange(1, nst) / nst
    V = []; add = lambda p, f: (V.append((float(p[0]), float(p[1]), float(f))), len(V) - 1)[1]
    cols = []
    for x in xs_:
        col = []
        lipU = None
        h = float(U(x) - L(x)); oB, oL, oF = min(0.3, 0.12 * h), min(0.6, 0.24 * h), min(1.4, 0.4 * h)      # (inside offsets, held inside the opening near the corners)
        for top, F in ((True, U), (False, L)):
            p = np.array([x, float(F(x))]); n = normal(F, x, top)
            lip = max(skin(*(p + 0.3 * n)), skin(*(p + 0.15 * n)))
            if LID_GEOM and inball(*p): lip = min(lip, float(ball(*p)) + MT)      # (the margin MT thick, its back on the ball)
            rd = ring_dists(x, top)
            while LID_GEOM and rd[0] > 1.0 and not np.isfinite(skin(*(p + (rd[0] + 0.8) * n))): rd = rd * 0.92      # (held inside the eye piece)
            ring = [add(p + r * n, lid_skin(p, n, r, top, k == 0, rd[0])) for k, r in enumerate(rd)] + [add(p, lip)]
            # (the back edge of the margin lies on the ball: the posterior lid margin is apposed to the globe, its tear film
            # between (eyelid anatomy, e.g. Kakizaki 2009 / standard texts). Where the lid stands further off the ball than a
            # margin's thickness, the margin's top face widens instead of the lid's back face turning to the camera; past
            # the ball's edge on the nose side it lies on the floor the caruncle sits on)
            q = p - oB * n; bb = float(ball(*q)) + 0.1 if inball(*q) else floor_at(*q) + 0.6
            back = add(q, min(lip - 0.5, max(bb, lip - 3.0 * MT)))
            q2 = p - oL * n; bq = float(ball(*q2)) - 0.3 if inball(*q2) else floor_at(*q2)
            lin = add(q2, min(bq, V[back][2] - 0.3))
            q3 = p - oF * n; fq = float(ball(*q3)) - 2.0 if inball(*q3) else floor_at(*q3)
            frn = add(q3, min(fq, V[lin][2] - 0.3))
            seg = ring + [back, lin, frn]
            col += seg if top else seg[::-1]
            if top: fu = q3
            else: fl_ = q3
        # floor rows between the fornices
        mids = []
        for k in range(1, NFLOOR + 1):
            t = k / (NFLOOR + 1); q = fu * (1 - t) + fl_ * t; mids.append(add(q, floor_at(*q)))
        nU = len(cset) + 4; col = col[:nU] + mids + col[nU:]
        cols.append(col)
    F_ = []
    def quad(a, b, c, d):
        q = [a, b, c, d]; q = [v for j, v in enumerate(q) if v not in q[:j]]
        if len(q) >= 3: F_.append(q)
    for c0, c1 in zip(cols[:-1], cols[1:]):
        for k in range(len(c0) - 1): quad(c0[k], c1[k], c1[k + 1], c0[k + 1])
    # the corners: the margins meet in one point, everything inside it in one point behind; the skin rings fan round
    M = len(cols[0]); nS = len(cset)
    for end, (cx_, cz_), sgn in ((0, (xE, zE), -1), (1, (XLc, ZLc), +1)):
        col = cols[0] if end == 0 else cols[-1]
        Cp = np.array([cx_, cz_]); lipC = 0.5 * (V[col[nS]][2] + V[col[M - 1 - nS]][2])
        iC = add(Cp, lipC)
        inward = np.array([-sgn, 0.0])      # (into the opening)
        iB = add(Cp + 0.15 * inward, min(lipC - 0.5, max(floor_at(*(Cp + 0.15 * inward)) + 0.6, lipC - 3.0 * MT)))
        q = Cp + 0.4 * inward; iD = add(q, min(floor_at(*q), lipC - MT - 0.5))
        # corner column: rows [skin rings (upper)] C B D ... D B C [skin rings (lower)]: upper skin rings are the column's
        # own projected to the corner along the upper lid's normal, lower likewise; the fan joins them round the tip
        nu_ = normal(U, cx_ - sgn * 0.3, True); nl_ = normal(L, cx_ - sgn * 0.3, False)
        upS = [add(Cp + r * nu_, skin(*(Cp + r * nu_))) for r in cset]; loS = [add(Cp + r * nl_, skin(*(Cp + r * nl_))) for r in cset]
        ccol = upS + [iC, iB] + [iD] * (M - 2 * nS - 4) + [iB, iC] + loS[::-1]
        a, b = (ccol, col) if end == 0 else (col, ccol)
        for k in range(M - 1): quad(a[k], b[k], b[k + 1], a[k + 1])
        # the fan round the tip: rays between the two lids' normals, round the outside of the corner
        a0, a1 = np.arctan2(nu_[1], nu_[0]), np.arctan2(nl_[1], nl_[0])
        if end == 0:
            a1 = a1 + 2 * np.pi if a1 < a0 else a1      # (sweeping through the nose side, angle pi)
        else:
            a1 = a1 - 2 * np.pi if a1 > a0 else a1      # (through the temple side, angle 0)
        nf = NFAN if end == 0 else NFAN_L; rays = [upS[::-1]]
        for ang in np.linspace(a0, a1, nf + 2)[1:-1]:
            d = np.array([np.cos(ang), np.sin(ang)]); rays.append([add(Cp + r * d, skin(*(Cp + r * d))) for r in cset[::-1]])
        rays.append(loS[::-1])
        for r0, r1 in zip(rays[:-1], rays[1:]):
            F_.append([iC, r0[0], r1[0]])
            for k in range(nS - 1): quad(r0[k], r0[k + 1], r1[k + 1], r1[k])
    # every face wound the same way in the front view; the crease runs along the margins' front and back edges
    Va = np.array(V)
    F2 = orient(F_); crease = []
    fr = [c[nS] for c in cols]; frl = [c[M - 1 - nS] for c in cols]; bk = [c[nS + 1] for c in cols]; bkl = [c[M - 2 - nS] for c in cols]
    for line, w in ((fr, CREASE_FRONT), (frl, CREASE_FRONT), (bk, CREASE_BACK), (bkl, CREASE_BACK)):
        crease += [[a, b, w] for a, b in zip(line[:-1], line[1:])]
    outer = [c[0] for c in cols]
    return dict(V=[list(v) for v in V], F=F2, crease=crease, vcrease=[], frame='sculpt mm: x from the midline, z up from the subnasale, forward; +x eye',
                skin_rings=[float(v) for v in cset], stations=[float(x) for x in xs_], corners=[[float(xE), float(zE)], list(XL_CORNER)],
                front_upper=[[float(x), float(U(x))] for x in xs_],
                front_lower=[[float(x), float(L(x))] for x in xs_])


def footprint(cage, cx, cz):
    """faces of the eye piece the cage replaces: centroid inside the cage's outer boundary, or within HOLE of it"""
    from matplotlib.path import Path
    PV = np.array(cage['V']); Bl = _loop(cage['F']); B = PV[Bl][:, :2]
    Q = np.stack([cx, cz], 1); ins = Path(B).contains_points(Q)
    a, b = B, np.roll(B, -1, 0); ab = b - a; L2 = (ab ** 2).sum(1) + 1e-12
    d = np.full(len(Q), 1e9)
    for k in range(0, len(Q), 4000):
        q = Q[k:k + 4000, None, :]; t = np.clip(((q - a) * ab).sum(2) / L2, 0, 1); pr = a + t[..., None] * ab
        d[k:k + 4000] = np.sqrt(((q - pr) ** 2).sum(2)).min(1)
    return ins | (d < HOLE)


def orient(F):
    """faces turned to one consistent winding (breadth first over shared edges), as Blender's recalc would; an edge shared
    by more than two faces is reported"""
    from collections import defaultdict, deque
    F = [list(f) for f in F]; E = defaultdict(list)
    for i, f in enumerate(F):
        for a, b in zip(f, f[1:] + f[:1]): E[(min(a, b), max(a, b))].append(i)
    bad = [e for e, v in E.items() if len(v) > 2]
    if bad: print('    cage: %d edges shared by more than two faces' % len(bad), bad[:5])
    seen = [False] * len(F)
    for s0 in range(len(F)):
        if seen[s0]: continue
        seen[s0] = True; Q = deque([s0])
        while Q:
            i = Q.popleft(); f = F[i]
            for a, b in zip(f, f[1:] + f[:1]):
                for j in E[(min(a, b), max(a, b))]:
                    if seen[j]: continue
                    g = F[j]; same = any(g[k] == a and g[(k + 1) % len(g)] == b for k in range(len(g)))
                    if same: F[j] = g[::-1]
                    seen[j] = True; Q.append(j)
    return F


# ---- the caruncle and the plica (John 2026-12-09: "Model the caruncle properly in blender first") ----
# Until now the caruncle was a sheet the creator laid on its own floor in its own eye frame, while the lining of the
# opening came through the eye warp in another: on the Reference face the lining stood 0.5 to 1.0 mm in front of the
# sheet's skirt and showed as a wedge between the caruncle and the white. Here the caruncle is modelled with the corner,
# in the sculpt's frame, as a cage Blender subdivides; the creator carries it with the same warp as the lining.
CAR_W, CAR_H = 3.0, 5.0     # the caruncle, mm broad and high: "about 5 mm high and 3 mm broad", ovoid (Eye 2008, eye2008316)
CAR_RISE = 1.2              # its mound over the floor, mm: the creator's own value (no published figure found). EXPERIMENTAL
CAR_IN = 0.7                # the mound's nose edge from the inner corner, mm: the lacus lacrimalis round it. EXPERIMENTAL
PLICA_W = 2.0               # the plica semilunaris, mm from the caruncle to its free edge. EXPERIMENTAL (commonly quoted, no source read)
PLICA_HOLLOW = 0.8          # its free edge a crescent, hollow toward the cornea (Gray's): this much further in at mid height, mm. EXPERIMENTAL
PLICA_ON_BALL = 2.5         # the free edge at least this far onto the ball's own outline, mm: the ball comes out of the lining 1.85 mm inside its outline (measured, Reference face); the creator's 0.5 left lining showing. EXPERIMENTAL
CAR_FILM = 0.06             # over the floor and the ball, mm (the creator's film)
CAR_OVER = 0.15             # the sheet at least this far in front of the built lining, mm. EXPERIMENTAL
LIN_CAP = 0.8               # lining counted only up to this far over the caruncle's floor or the ball, mm (above that it is a lid). EXPERIMENTAL
CAR_TUCK = 0.4              # under each lid's edge, mm


def caruncle_frame(G, walls_fn, Hf, globe, lin=None):
    """the caruncle's own frame from the corner: functions of front-view points (x, z) arrays -> the surface's forward
    depth, the tint parameter (0 the mound's middle, 0.5 its edge, 1 the plica's free edge), the lining's depth under it"""
    gx, gz, gf, gr = globe; xE = G['xE']; U, L = lid_lines(G, walls_fn)
    xc = xE + CAR_IN + 0.5 * CAR_W; a, b = 0.5 * CAR_W, 0.5 * CAR_H; zc = 0.5 * float(U(xc) + L(xc))
    def edge(v):      # the plica's free edge at the height fraction v between the lids
        v = np.asarray(v, float); x1 = xc + a + PLICA_W - PLICA_HOLLOW * np.sin(np.pi * np.clip(v, 0, 1))
        for _ in range(3):      # (and onto the ball at that height)
            z = L(x1) + (U(x1) - L(x1)) * v; q = gr * gr - (z - gz) ** 2
            x1 = np.maximum(x1, np.where(q > 0, gx - np.sqrt(np.maximum(q, 0)) + PLICA_ON_BALL, x1))
        return x1
    def lining(x, z):      # the built lining under a point: read off the mesh where given, held to LIN_CAP over the caruncle's floor (the lids' skin is not lining)
        x = np.asarray(x, float); z = np.asarray(z, float); f0 = Hf.floor(x, z)
        if lin is None: return f0
        q_ = gr * gr - (x - gx) ** 2 - (z - gz) ** 2; top_ = np.where(q_ > 0, np.maximum(f0 + FLOOR_GAP, gf + np.sqrt(np.maximum(q_, 0))), f0 + FLOOR_GAP)      # (the floor, or the ball where it stands in front)
        a_ = lin(x, z); return np.where(np.isfinite(a_), np.minimum(a_, top_ + LIN_CAP), f0)
    def vfrac(x, z):
        zt, zb = U(x) + CAR_TUCK, L(x) - CAR_TUCK; return (z - zb) / np.maximum(zt - zb, 1e-6)
    def surf(x, z):
        x = np.asarray(x, float); z = np.asarray(z, float)
        fl = Hf.floor(x, z) + FLOOR_GAP; q = gr * gr - (x - gx) ** 2 - (z - gz) ** 2
        base = np.where(q > 0, np.maximum(fl, gf + np.sqrt(np.maximum(q, 0))), fl) + CAR_FILM
        base = np.maximum(base, lining(x, z) + CAR_OVER)      # (never under the built lining: near the ball that is the lids' back faces, in front of the floor)
        r2 = ((x - xc) / a) ** 2 + ((z - zc) / b) ** 2
        lidc = np.clip(np.minimum(U(x) - z, z - L(x)) / 0.6, 0, 1)      # (flat under the lids: the margins lie on the bed there)
        return base + CAR_RISE * np.maximum(1 - r2, 0) ** 2 * lidc
    def tint(x, z):
        x = np.asarray(x, float); z = np.asarray(z, float); r = np.sqrt(((x - xc) / a) ** 2 + ((z - zc) / b) ** 2)
        xm = xc + a * np.sqrt(np.maximum(1 - ((z - zc) / b) ** 2, 0)); xe = edge(vfrac(x, z))
        t = np.clip((x - xm) / np.maximum(xe - xm, 1e-6), 0, 1)
        return np.where((r <= 1) | (x < xc), 0.5 * np.minimum(r, 0.9), 0.5 + 0.5 * t)
    return dict(xc=xc, zc=zc, x0=xE + 0.3, edge=edge, U=U, L=L, surf=surf, tint=tint, lining=lining)


def caruncle_cage(G, walls_fn, Hf, globe, lin=None, n=12, m=8):
    """The control cage of the caruncle with the plica: a sheet of n by m quads from the inner corner to the plica's free
    edge, between the two lids (tucked CAR_TUCK under each), sculpt mm (x, up, forward)"""
    C = caruncle_frame(G, walls_fn, Hf, globe, lin); V = []; F = []
    for i in range(n + 1):
        for j in range(m + 1):
            u, v = i / n, j / m; x = C['x0'] + (float(C['edge'](v)) - C['x0']) * u
            zt, zb = float(C['U'](x)) + CAR_TUCK, float(C['L'](x)) - CAR_TUCK; z = zb + (zt - zb) * v
            V.append([float(x), float(z), float(C['surf'](np.array([x]), np.array([z]))[0])])
    for i in range(n):
        for j in range(m):
            k = i * (m + 1) + j; F.append([k, k + m + 1, k + m + 2, k + 1])
    return dict(V=V, F=orient(F), crease=[], vcrease=[], frame='sculpt mm: x from the midline, z up from the subnasale, forward; +x eye',
                size=[CAR_W, CAR_H, CAR_RISE], centre=[float(C['xc']), float(C['zc'])], plica=[PLICA_W, PLICA_HOLLOW, PLICA_ON_BALL])


def caruncle_table(cage, patchfile, G, walls_fn, Hf, globe, lin=None):
    """the caruncle for the creator: Blender's patch when it is this cage's, else the cage; triangles, with each point's
    tint parameter and the lining's depth under it"""
    ck = hashlib.sha1(json.dumps(cage).encode()).hexdigest()[:12]; V, F, src = np.array(cage['V']), cage['F'], 'cage only'
    if patchfile and os.path.exists(patchfile):
        pj = json.load(open(patchfile))
        if pj.get('cage_key') == ck: V, F, src = np.array(pj['V']), pj['F'], 'Blender'
        else: print('    caruncle: the Blender patch is for another cage (%s, this one %s): the cage stands in' % (pj.get('cage_key'), ck))
    C = caruncle_frame(G, walls_fn, Hf, globe, lin); T = [[f[0], f[k], f[k + 1]] for f in F for k in range(1, len(f) - 1)]
    print('    caruncle: %d points, %d triangles (%s), key %s' % (len(V), len(T), src, ck))
    return dict(V=V, T=np.array(T), U=C['tint'](V[:, 0], V[:, 1]), B=C['lining'](V[:, 0], V[:, 1]), key=ck)
