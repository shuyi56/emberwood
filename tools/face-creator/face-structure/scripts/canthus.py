"""Stage 5c of the retopology: the sculpt's inner eye corner re-cut (John 2026-12-08: "what's wrong with our facial shape,
we can't make tight cusps like that"; chose "Re-cut the sculpt's inner corner").

Measured on the sculpt's eye piece (front view, 0.05 mm raster, section cuts every 1 mm): the lid margins are squared
walls only from x 22 to 24 mm out from the midline (wall drop 2.5 to 4 mm over 0.5 mm). Toward the nose they fade into
a shallow groove (drop 0.6 to 1.2 mm) that runs out near x 17. So the opening's crisp end sits at x 22, which puts the
inner corners 44 mm apart. The norm is 32.9 +- 3.4 mm in women (inner intercanthal distance, PMC10371930). The face
creator's eye warp then pulled that soft end 6.7 mm toward the nose, which stretched the groove into a cone 4 mm long.

The re-cut: each lid margin is carried on along its own tangent at x 24 (where both walls are crisp) until the two meet.
Measured: the upper margin falls 0.65 mm for each mm toward the nose, and the lower one rises 0.20 mm. They meet at x 15.7,
z 44.3 (sculpt mm), so the inner corners are 31.4 mm apart, inside the norm. The angle between the lids there is 44
degrees (the medial canthal angle: 35.8 +- 5.9 in Caucasian faces, 41.3 +- 4.6 in Asian faces, PMC5432423), with a steep
upper lid and a lower lid that bends gently up into the point. Inside the new outline the skin is pushed back to the
opening's floor, so the margins stay square walls right to the corner. Under the new lower margin and over the upper one the sculpt's groove left
the skin low, so there the skin is raised to a margin's height for 2.5 mm out (raised only). The floor eases from the existing one at x 24
(5.3 mm behind the lids) to 1.5 mm behind the skin at the corner: the lids meet there, and the caruncle lies just inside.
Where the eyeball lies under the new opening the floor goes
behind it (0.5 mm), or the floor would stand up to 6 mm in front of the white and hide it. Only points in front of that floor move. The sculpt is mirror-symmetric here (the left side measures within 0.05 mm),
so one outline serves both eyes, by |x|.

    canthus(PP, PT, flat) -> PP with the corner re-cut (sculpt mm: x, up, forward), info
"""
import numpy as np

X0 = 24.0          # where both lid walls are crisp (drop over 0.5 mm: upper 4.1, lower 2.7)
SU, SL = 0.65, 0.20  # the margins' own slopes there, toward the nose (mm per mm): upper falls, lower rises
TIP_D = 3.5        # floor at the corner, mm behind the skin there
EDGE = 0.35        # the wall's width, mm (about half the sculpt's 0.67 mm edge)
SNAP = 0.4         # points this near a new margin are moved onto it (the sculpt's edges are 0.67 mm)
GAP = 3.0          # the floor this far behind the eyeball's front where the ball lies under the opening
BAND = 2.5         # the margins' ledge, mm out from the outline, raised to the lip's height
FADE = 1.5         # past X0 toward the temple the carve fades out over this, into the existing opening


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _front(P, T, x0, x1, z0, z1, res):
    """the frontmost forward depth on a front-view raster (rows from z1 down)"""
    W = int((x1 - x0) / res); H = int((z1 - z0) / res); dep = np.full((H, W), -1e9)
    A = P[T]
    m = (A[:, :, 0].max(1) >= x0) & (A[:, :, 0].min(1) <= x1) & (A[:, :, 1].max(1) >= z0) & (A[:, :, 1].min(1) <= z1)
    for a, b, c in A[m]:
        xa = (np.array([a[0], b[0], c[0]]) - x0) / res; za = (z1 - np.array([a[1], b[1], c[1]])) / res
        i0, i1 = max(0, int(np.floor(xa.min()))), min(W - 1, int(np.ceil(xa.max())))
        j0, j1 = max(0, int(np.floor(za.min()))), min(H - 1, int(np.ceil(za.max())))
        if i1 < i0 or j1 < j0: continue
        gx, gz = np.meshgrid(np.arange(i0, i1 + 1) + 0.5, np.arange(j0, j1 + 1) + 0.5)
        d = (za[1] - za[2]) * (xa[0] - xa[2]) + (xa[2] - xa[1]) * (za[0] - za[2])
        if abs(d) < 1e-12: continue
        l1 = ((za[1] - za[2]) * (gx - xa[2]) + (xa[2] - xa[1]) * (gz - za[2])) / d
        l2 = ((za[2] - za[0]) * (gx - xa[2]) + (xa[0] - xa[2]) * (gz - za[2])) / d; l3 = 1 - l1 - l2
        ok = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6); f = l1 * a[2] + l2 * b[2] + l3 * c[2]
        sub = dep[j0:j1 + 1, i0:i1 + 1]; w = ok & (f > sub); sub[w] = f[w]
    dep[dep < -1e8] = np.nan
    return x0 + (np.arange(W) + 0.5) * res, z1 - (np.arange(H) + 0.5) * res, dep


def walls(xs, zs, dep, x, zc=45.5, k=10):
    """the upper and lower lid margins in one column: the steepest drop into the opening over k rows, above and below zc"""
    i = np.argmin(abs(xs - x)); c = dep[:, i]; res = abs(zs[1] - zs[0])
    dn = np.full(len(c), np.nan); dn[:-k] = c[:-k] - c[k:]; up = np.full(len(c), np.nan); up[k:] = c[k:] - c[:-k]
    a = (zs > zc) & (zs < zc + 8); b = (zs < zc) & (zs > zc - 7)
    ju = np.nanargmax(np.where(a, dn, -9)); jl = np.nanargmax(np.where(b, up, -9))
    return zs[ju] - k * res / 2, dn[ju], zs[jl] + k * res / 2, up[jl], np.nanmin(c[(zs > zc - 7) & (zs < zc + 8)])


def canthus(PP, PT, flat, globe=None, remeshing=True, model=None):
    P = np.vstack([PP, flat]); T = np.where(PT < 0, len(PP) + (-1 - PT), PT)
    xs, zs, dep = _front(P, T, X0 - 12, X0 + (25 if model else 4), 30 if model else 34, 66 if model else 58, 0.05)      # (modelled: tall enough for the lids up to the crease and the fold over it)
    zu0, du0, zl0, dl0, F0 = walls(xs, zs, dep, X0)
    xE = X0 - (zu0 - zl0) / (SU + SL); zE = zu0 - SU * (X0 - xE)
    surfE = np.nanmax(dep[np.abs(zs - zE) < 0.3][:, np.abs(xs - xE) < 0.3])
    FE = surfE - TIP_D
    au, al = np.arctan(SU), np.arctan(SL)
    ax = np.abs(PP[:, 0]); z = PP[:, 1]; f = PP[:, 2]
    zu = zu0 - SU * (X0 - ax); zl = zl0 + SL * (X0 - ax)
    su, sl_ = (zu - z) * np.cos(au), (z - zl) * np.cos(al)
    # (the sculpt's edges do not run along the new margins, so a carve through them left a saw-tooth edge a triangle deep:
    # points within SNAP of a margin are moved onto it, square to it in the front view, so the wall stands on the line)
    near_u = (np.abs(su) < SNAP) & (np.abs(su) <= np.abs(sl_)); near_l = (np.abs(sl_) < SNAP) & ~near_u
    zone = sm(X0 + FADE, X0, ax) * (ax > xE + 0.6)
    dz_snap = np.where(near_u, su * np.cos(au), 0) + np.where(near_l, -sl_ * np.cos(al), 0)
    dx_snap = np.where(near_u, -su * np.sin(au), 0) + np.where(near_l, -sl_ * np.sin(al), 0)
    inside0 = np.where(near_u, su >= 0, np.where(near_l, sl_ >= 0, True))
    z = z + dz_snap * zone; axn = ax + dx_snap * zone
    zu = zu0 - SU * (X0 - axn); zl = zl0 + SL * (X0 - axn)
    su, sl_ = (zu - z) * np.cos(au), (z - zl) * np.cos(al)
    snapped = (near_u | near_l) & (zone > 0.5)
    s = np.minimum(su, sl_)      # (distance inside the outline, square to each margin)
    s = np.where(snapped, np.where(inside0, EDGE, -1e-3), s)      # (a snapped point is on the line: in the floor if it came from inside, on the lip if not)
    t = np.clip((X0 - ax) / (X0 - xE), 0, 1); floor = F0 + (FE - F0) * t
    if globe is not None:      # (and behind the eyeball wherever it lies under the opening, so the white shows up to its own edge)
        gx, gz, gf, gr = globe; q = gr * gr - (ax - gx) ** 2 - (z - gz) ** 2
        floor = np.where(q > 0, np.minimum(floor, gf + np.sqrt(np.maximum(q, 0)) - GAP), floor)
    w = sm(0, EDGE, s) * sm(X0 + FADE, X0, ax) * (ax > xE - 1)
    push = w * np.maximum(0, f - floor)
    # the lids' own margins, outside the outline: the sculpt's groove ran under the new lower margin and over the upper one,
    # so the skin there is raised to a margin's height (the lip at X0, easing to the skin at the corner), blending back to the
    # lid's own skin BAND mm out. Raised only, never cut.
    lipU = np.nanmax(dep[(zs > zu0) & (zs < zu0 + 1.5)][:, np.abs(xs - X0) < 0.1]); lipL = np.nanmax(dep[(zs < zl0) & (zs > zl0 - 1.5)][:, np.abs(xs - X0) < 0.1])
    def look(xq, zq):
        i = np.clip(np.round((xq - xs[0]) / (xs[1] - xs[0])).astype(int), 0, len(xs) - 1); j = np.clip(np.round((zq - zs[0]) / (zs[1] - zs[0])).astype(int), 0, len(zs) - 1)
        return dep[j, i]
    raise_ = np.zeros(len(PP))
    for lip, dist, zline, nz in ((lipU, (z - zu) * np.cos(au), zu, np.cos(au)), (lipL, (zl - z) * np.cos(al), zl, -np.cos(al))):
        L = lip + (surfE - lip) * t
        ref = look(np.clip(ax, xs[0], xs[-1]), zline + np.sign(nz) * BAND / abs(nz))
        q = np.clip(dist / BAND, 0, 1); tgt = L + (ref - L) * sm(0, 1, q)
        wb = (dist >= 0) * (dist < BAND) * sm(X0 + FADE, X0, ax) * (ax > xE - 0.5) * sm(xE - 0.5, xE + 0.5, ax)
        raise_ = np.maximum(raise_, wb * np.maximum(0, np.nan_to_num(tgt, nan=-1e9) - f))
    out = PP.copy(); out[:, 2] = f - push + raise_; out[:, 1] = z; out[:, 0] = np.sign(PP[:, 0]) * axn
    front0 = (f > np.nan_to_num(look(np.clip(ax, xs[0], xs[-1]), PP[:, 1]), nan=1e9) - 0.4) | (push > 0) | (raise_ > 0) | snapped      # (the sculpt's front sheet at each point, before the re-cut)

    def design(aq, zq):
        """the re-cut surface's forward depth at front-view points (|x|, z): the floor inside the outline, the lids'
        raised margins or the sculpt's own skin outside it"""
        zuq = zu0 - SU * (X0 - aq); zlq = zl0 + SL * (X0 - aq); tq = np.clip((X0 - aq) / (X0 - xE), 0, 1)
        sq = np.minimum((zuq - zq) * np.cos(au), (zq - zlq) * np.cos(al))
        fl = F0 + (FE - F0) * tq
        if globe is not None:      # (eased in over the ball's edge, not a cliff at its outline)
            gx, gz, gf, gr = globe; qq = gr * gr - (aq - gx) ** 2 - (zq - gz) ** 2; rq = np.sqrt(np.maximum(qq, 0))
            fl = fl - sm(0, 2.5, rq) * np.maximum(0, fl - (gf + rq - GAP))
        org = look(np.clip(aq, xs[0], xs[-1]), zq); sk = org.copy()
        for lip, dist, zline, nz in ((lipU, (zq - zuq) * np.cos(au), zuq, np.cos(au)), (lipL, (zlq - zq) * np.cos(al), zlq, -np.cos(al))):
            L = lip + (surfE - lip) * tq; ref = look(np.clip(aq, xs[0], xs[-1]), zline + np.sign(nz) * BAND / abs(nz))
            tg = L + (ref - L) * sm(0, 1, np.clip(dist / BAND, 0, 1)); wb = (dist >= 0) * (dist < BAND)
            sk = np.where(wb > 0, np.maximum(sk, np.nan_to_num(tg, nan=-1e9)), sk)
        return np.where(sq > 0, np.minimum(fl, sk), sk), fl

    # the corner remeshed (John 2026-12-08: "Rebuild corner edges"): the sculpt's triangles run across the new margins, so
    # even snapped the edge was ragged. Inside the corner region the front sheet is taken out and laid again from points
    # placed along the margins (a row on the lip and a row 0.04 mm inside it on the floor, 0.3 mm apart, so the wall is one
    # strip of triangles standing on the line), a 0.45 mm lattice inside and out, and the hole's own rim; triangulated in
    # the front view (Delaunay) and lifted to the re-cut surface. Each side separately.
    G = dict(front=np.concatenate([front0, np.zeros(0, bool)]), xE=xE, zE=zE, X0=X0, zu0=zu0, zl0=zl0, SU=SU, SL=SL, au=au, al=al)
    extra = None
    if model:
        # the corner seated on the creator's own lid bed and modelled as a cage (canthus_model.py; John 2026-12-08:
        # "Model that area properly in blender so it can be warped")
        import canthus_model as CM
        Hf, hinfo = CM.hollow(design, G, look, lambda x: walls(xs, zs, dep, x), model['bed'], model['apex'])
        out[:, 2] += Hf(np.abs(out[:, 0]), out[:, 1], out[:, 2])
        fr = flat[:, 2] > -25; dgrid = np.zeros(len(flat)); dgrid[fr] = Hf(np.abs(flat[fr, 0]), flat[fr, 1], flat[fr, 2])
        design0 = design
        def design(aq, zq):      # noqa: F811 (the re-cut surface, seated)
            sk, fl = design0(aq, zq); h = Hf(aq, zq); return sk + h, np.minimum(fl + h, Hf.floor(aq, zq))
        cage = CM.cage_full(design, G, look, lambda x: walls(xs, zs, dep, x, zc=46.3), Hf, globe)
        G['model'] = dict(cage=cage, patch=model.get('patch'))
        extra = dict(dgrid=dgrid, cage=cage, hollow=hinfo, G={k: float(v) for k, v in G.items() if k not in ('front', 'model')})
    out, PTn, nnew, keepT, newside = remesh(out, PT, design, G)
    info = dict(x_corner=round(float(xE), 2), z_corner=round(float(zE), 2), en_en=round(2 * float(xE), 1),
                angle=round(float(np.degrees(au + al)), 1), margins_at_X0=[round(float(zu0), 2), round(float(zl0), 2)],
                wall_drops_at_X0=[round(float(du0), 2), round(float(dl0), 2)], floor_X0=round(float(F0), 2), floor_tip=round(float(FE), 2),
                moved=int((push > 0.01).sum()), max_push=round(float(push.max()), 2), snapped=int(snapped.sum()), raised=int((raise_ > 0.01).sum()), max_raise=round(float(raise_.max()), 2), lips_X0=[round(float(lipU), 2), round(float(lipL), 2)])
    info['remeshed_faces'] = nnew
    if extra is not None:
        # the caruncle, on the finished corner: the lining under it is read off the built mesh (the +x eye), since near the
        # ball the lining is the lids' back faces, in front of the floor the cage was given
        import canthus_model as CM
        Tf = PTn[(PTn >= 0).all(1)]; xl_, zl_, dl_ = _front(out, Tf, xE - 1.5, xE + 9.0, zE - 7.0, zE + 7.0, 0.05); dl_ = np.where(dl_ < -1e8, np.nan, dl_)
        def lining(xq, zq):
            i = np.clip(np.round((np.asarray(xq, float) - xl_[0]) / (xl_[1] - xl_[0])).astype(int), 0, len(xl_) - 1); j = np.clip(np.round((np.asarray(zq, float) - zl_[0]) / (zl_[1] - zl_[0])).astype(int), 0, len(zl_) - 1)
            return dl_[j, i]
        wcar = lambda x: walls(xs, zs, dep, x, zc=46.3)
        car = CM.caruncle_cage(G, wcar, Hf, globe, lining); extra['car'] = car; extra['cartab'] = CM.caruncle_table(car, model.get('car_patch'), G, wcar, Hf, globe, lining)
        ip = []
        for sd in (1, -1):      # (which of the new faces are the modelled patch: the last of each side's block)
            nb = int((newside == sd).sum()); npch = G['model']['npatch'].get(sd, 0); ip += [False] * (nb - npch) + [True] * npch
        extra['ispatch'] = np.concatenate([np.zeros(int(keepT.sum()), bool), np.array(ip, bool)])
        info['hollow'] = extra['hollow']; return out, PTn, info, keepT, newside, extra
    return out, PTn, info, keepT, newside


def _detached(T, keepT, NF):
    """old faces (T[keepT]) in pieces that no longer touch the head's grid (negative indices) through the kept and new
    faces: True per face of T"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    A = np.vstack([T[keepT], NF]); off = -A.min() + 1 if A.min() < 0 else 0; B = A + off      # (grid points first, then the piece's own)
    n = int(B.max()) + 1; E = np.r_[B[:, [0, 1]], B[:, [1, 2]], B[:, [2, 0]]]
    _, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)), directed=False)
    joined = np.zeros(lab.max() + 1, bool); joined[np.unique(lab[B[A < 0]])] = True
    out = np.zeros(len(T), bool); k = np.where(keepT)[0]; out[k] = ~joined[lab[B[:len(k), 0]]]
    return out


def remesh(PP, PT, design, G, STEP=0.3, LAT=0.45, OFF=0.04):
    from scipy.spatial import Delaunay
    from collections import Counter
    from matplotlib.path import Path
    xE, X0 = G['xE'], G['X0']
    P = PP.copy(); T = PT.copy(); new_faces = []; sides = []; keepT = np.ones(len(T), bool); added = 0
    for side in (1, -1):
        own = (T >= 0).all(1)
        A = P[np.where(T >= 0, T, 0)]
        cx = np.abs(A[:, :, 0]).mean(1); cz = A[:, :, 1].mean(1); cs = np.sign(A[:, :, 0].mean(1))
        zuc = G['zu0'] - G['SU'] * (X0 - cx); zlc = G['zl0'] + G['SL'] * (X0 - cx)
        _, fl0 = design(np.abs(A[:, :, 0]).ravel(), A[:, :, 1].ravel()); fl0 = fl0.reshape(-1, 3)
        reg = own & (cs == side) & (cx > xE - 1.0) & (cx < X0 - 0.3) & (cz < zuc + BAND + 0.2) & (cz > zlc - BAND - 0.2)
        if G.get('model'):      # (the modelled corner's footprint: everything within its outer ring plus a margin of the outline)
            import canthus_model as CM
            reg = own & (cs == side) & CM.footprint(G['model']['cage'], cx, cz)
        reg &= G['front'][np.where(T >= 0, T, 0)].all(1)      # (the front sheet only: the skin and the floor, not the lining curled under the lids behind it)
        if not reg.any(): continue
        # the region as one piece with one rim: the largest edge-connected set, holes inside it filled
        vs = np.zeros(len(P), bool); vs[T[reg].ravel()] = True
        reg |= own & (cs == side) & vs[np.where(T >= 0, T, 0)].all(1)      # (a face left out whose corners are all in: a pin hole)
        R = np.where(reg)[0]
        ec = Counter(); 
        for t in R:
            a, b, c = T[t]
            for e in ((a, b), (b, c), (c, a)): ec[(min(e), max(e))] += 1
        rim = [e for e, k in ec.items() if k == 1]
        nxt = {}
        for t in R:
            a, b, c = T[t]
            for u_, v_ in ((a, b), (b, c), (c, a)):
                if ec[(min(u_, v_), max(u_, v_))] == 1: nxt.setdefault(u_, []).append(v_)
        loops = []; used = set()
        for s0 in list(nxt):
            for k0 in nxt[s0]:
                if (s0, k0) in used: continue
                L = [s0]; used.add((s0, k0)); k = k0; guard = 0
                while k != s0 and guard < 100000:
                    L.append(k); nk = [v for v in nxt.get(k, []) if (k, v) not in used]
                    if not nk: break
                    used.add((k, nk[0])); k = nk[0]; guard += 1
                loops.append(L)
        loops.sort(key=len, reverse=True); rimL = loops[0]
        if __import__('os').environ.get('CANTHUS_DEBUG'): np.savez('/tmp/wf/blend/loops_%d.npz' % side, *[P[l] for l in loops])
        poly = Path(np.stack([np.abs(P[rimL, 0]), P[rimL, 1]], 1))
        print('    side %+d: %d faces, rim %d points, %d inner loops (%s)' % (side, len(R), len(rimL), len(loops) - 1, [len(l) for l in loops[1:6]]))
        rimset = set(rimL)
        if G.get('model'):
            def w2(Tri, Pt):
                a, b, c = Pt[Tri[:, 0]], Pt[Tri[:, 1]], Pt[Tri[:, 2]]
                return np.sign((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
            old_sign = np.sign(np.median(w2(T[R], P)))
            P, F = CM.join(P, rimL, side, G['model'], old_sign, enforce)
            keepT[R] = False; new_faces.append(F); sides.append(side); added += len(F)
            continue
        # interior vertices of the removed faces (not on the rim) are dropped
        # new points
        pts = []
        for line in ('u', 'l'):
            for ax_ in np.arange(xE + 0.05, X0 - 0.3, STEP):
                zl_ = G['zu0'] - G['SU'] * (X0 - ax_) if line == 'u' else G['zl0'] + G['SL'] * (X0 - ax_)
                ang = G['au'] if line == 'u' else G['al']; nz = np.cos(ang) * (1 if line == 'u' else -1); nx = -np.sin(ang)
                pts.append((ax_ + nx * 0.004, zl_ + nz * 0.004)); pts.append((ax_ - nx * OFF, zl_ - nz * OFF))
        pts.append((xE, G['zE']))
        gx_, gz_ = np.meshgrid(np.arange(xE - 1.0, X0, LAT), np.arange(G['zl0'] - 6, G['zu0'] + 6, LAT))
        Q = np.array(pts); L2 = np.stack([gx_.ravel(), gz_.ravel()], 1)
        zuq = G['zu0'] - G['SU'] * (X0 - L2[:, 0]); zlq = G['zl0'] + G['SL'] * (X0 - L2[:, 0])
        dl = np.minimum(np.abs(zuq - L2[:, 1]) * np.cos(G['au']), np.abs(L2[:, 1] - zlq) * np.cos(G['al']))
        L2 = L2[dl > 0.2]
        Q = np.vstack([Q, L2]); Q = Q[poly.contains_points(Q)]
        RP = np.stack([np.abs(P[rimL, 0]), P[rimL, 1]], 1)
        from scipy.spatial import cKDTree
        dR = cKDTree(RP).query(Q)[0]; Q = Q[dR > 0.22]
        # (no new point inside any rim edge's diametral circle, so every rim edge is a Delaunay edge and the new sheet
        # meets the old one edge to edge, with no crack)
        ra, rb = RP, np.roll(RP, -1, 0); mid = 0.5 * (ra + rb); rad = 0.5 * np.hypot(*(rb - ra).T) * 1.02
        dm, im = cKDTree(mid).query(Q, k=6); Q = Q[~(dm < rad[im]).any(1)]
        # (and none on the outside of the rim's own edges: points closer than 0.15 mm to a rim edge go)
        allp = np.vstack([RP, Q]); tri = Delaunay(allp)
        S_ = enforce(tri.simplices.copy(), allp, [(k, (k + 1) % len(RP)) for k in range(len(RP))]); C_ = allp[S_].mean(1)
        S_ = S_[poly.contains_points(C_)]
        es = set()
        for a_, b_, c_ in S_: es.update({(min(a_, b_), max(a_, b_)), (min(b_, c_), max(b_, c_)), (min(c_, a_), max(c_, a_))})
        miss = [k for k in range(len(RP)) if (min(k, (k + 1) % len(RP)), max(k, (k + 1) % len(RP))) not in es]
        print('    side %+d: rim edges missing from the new sheet: %d' % (side, len(miss)))
        # (where the rim climbs a lid's wall it folds over itself in the front view, and the sheet there can miss a rim
        # edge: closed with the rim's own next point, or with the one point that both ends already share)
        nR_ = len(RP); add = []; ms = set(miss)
        for k in miss:
            k1, k2 = (k + 1) % nR_, (k + 2) % nR_
            if k1 in ms: add.append([k, k1, k2]); continue
            na = set(S_[(S_ == k).any(1)].ravel()); nb = set(S_[(S_ == k1).any(1)].ravel()); com = (na & nb) - {k, k1}
            if com: add.append([k, k1, min(com, key=lambda v: np.hypot(*(allp[v] - 0.5 * (allp[k] + allp[k1]))))])
        if add: S_ = np.vstack([S_, np.array(add)])
        print('    side %+d: closed with %d triangles' % (side, len(add)))
        # drop slivers that bridge across the rim (all three on the rim and outside the polygon interior handled above)
        nR = len(RP); base = len(P)
        dq, _ = design(Q[:, 0], Q[:, 1])
        NP = np.stack([side * Q[:, 0], Q[:, 1], dq], 1)
        idx = np.concatenate([np.array(rimL), base + np.arange(len(Q))])
        F = idx[S_]
        # winding: as the removed faces had, in the front view
        def w2(Tri, Pt):
            a, b, c = Pt[Tri[:, 0]], Pt[Tri[:, 1]], Pt[Tri[:, 2]]
            return np.sign((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
        P = np.vstack([P, NP])
        old_sign = np.sign(np.median(w2(T[R], P)))
        ws = w2(F, P); F = np.where((ws != old_sign)[:, None], F[:, [0, 2, 1]], F)
        keepT[R] = False; new_faces.append(F); sides.append(side); added += len(F)
    if G.get('model') and new_faces:
        # (John 2026-12-09, "top lid ends in a weird spot": the old lid's lining, kept above because it is not on the front
        # sheet, was left as loose strips once the old lids round it went: one 18 mm long along the upper lid, standing up
        # to 2 mm in front of the cornea's apex and ending at the outer corner, one 9 mm under the lower lid. The modelled
        # corner brings its own lining, so any old piece no longer joined to the head is dropped)
        dt = _detached(T, keepT, np.vstack(new_faces)); keepT &= ~dt; print('    loose pieces of the old lids dropped: %d faces' % int(dt.sum()))
    T2 = np.vstack([T[keepT]] + new_faces) if new_faces else T
    # unused points stay in P (harmless), so the grid indices (negative) and every other index are unchanged
    return P, T2, int(added), keepT, (np.concatenate([np.full(len(f), sd) for f, sd in zip(new_faces, sides)]) if new_faces else np.zeros(0))


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def enforce(S, X, cons, it=4000):
    """Constrained edges into a Delaunay triangulation by edge flips (Lawson; Sloan 1993): each crossing edge whose two
    triangles form a convex quad is flipped until the constraint is an edge."""
    S = [list(t) for t in S]
    def edges():
        E = {}
        for i, t in enumerate(S):
            for k in range(3):
                a, b = t[k], t[(k + 1) % 3]; E.setdefault((min(a, b), max(a, b)), []).append(i)
        return E
    def crosses(a, b, c, d):
        A, B, C, D = X[a], X[b], X[c], X[d]
        if len({a, b, c, d}) < 4: return False
        return _cross(A, B, C) * _cross(A, B, D) < 0 and _cross(C, D, A) * _cross(C, D, B) < 0
    for a, b in cons:
        for _ in range(it):
            E = edges()
            if (min(a, b), max(a, b)) in E: break
            hit = [e for e in E if len(E[e]) == 2 and crosses(a, b, e[0], e[1])]
            if not hit: break
            done = False
            for e in hit:
                t1, t2 = E[e]; c, d = e
                p = [v for v in S[t1] if v not in e][0]; q = [v for v in S[t2] if v not in e][0]
                # convex quad p c q d: the new edge p-q must cross c-d
                if crosses(p, q, c, d):
                    S[t1] = [p, c, q]; S[t2] = [p, q, d]; done = True; break
            if not done: break
    return np.array(S)
