#!/usr/bin/env python3
"""The nose base re-meshed with its own edge flow: loops round each nostril (EXPERIMENTAL, John 2026-12-18 "Fix all the
problems with the nose", "Yes").

Why. The sculpt study (docs/faces/sculpt-study.md, "Whole-nose rebuild: stopped after four rounds") found the cause of
the nose's faults upstream of any tuning: the face's grid is laid on the nose along rays from one point inside it, so
it cannot hold a nostril (a cavity entered from below) or the wing's crease (an undercut). Its next step was a nose
patch with its own topology, loops round each nostril and along the alar crease as in a sculpt's edge flow, stitched
into the face. This is that patch, on the accepted solved face.

    python3 tools/solvers/face/nose_patch.py SOLVED_GEO.json OUTDIR [--cache DIR]

Stages, each cached on its own inputs (tools/hair/stage_cache.py):
  pits     the two nostrils as the mesh has them: a height map of the nose base seen from below, the pits standing over
           its opened baseline, each pit's centre, long axis and length
  field    mm along the surface from each nostril's axis (Dijkstra on the mesh's edges)
  remesh   the zone within `reach` of an axis is cut out; in it, rings at `ring` mm apart round each nostril (the
           iso-lines of the field, so the loops are evenly spaced on the surface), a fan inside the first ring; the
           zone's rim keeps the face's own points, so the patch is stitched to them one to one. Triangulated in the flat
           (constrained Delaunay) and lifted back onto the old surface: in this stage the SHAPE DOES NOT CHANGE.
  cavity   the loops inside each nostril's rim carried up and back into the nose (a bowl with a steep wall), the rim rolled in
Writes OUTDIR/geo-flow.json (the patch, shape unchanged), OUTDIR/geo.json (with the cavities), OUTDIR/patch.json (numbers and timings).
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', '..', 'hair'), HERE]
import stage_cache as sc      # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast as _fast  # noqa: E402      (rays in Rust when face_rs is installed: face_rs/README.md)

MM = 25.07      # mm per page unit (eye_face's frame: the eyeball's radius 12 mm)

PATCH = dict(
    pit_min=0.8,       # PROVISIONAL: mm a point of the base must stand over the opened baseline to count as nostril
    open_mm=9.0,       # the baseline's opening: wider than a nostril (5 to 7 mm across in the mesh), narrower than the base
    reach=26.0,        # PROVISIONAL: mm from a nostril's axis that its loops run: over the wing (ala about 5 mm thick, Farkas)
                       # and down its outside to the crease
    ring=0.5,          # mm between loops, and between points along a loop: the face mesh's own spacing at the nose base
    view=[0.0, -0.6, 0.8],
    smooth_n=8,        # PROVISIONAL: rounds of relaxing the patch's new points (see remesh)
    # the nostrils as cavities (stage `cavity`)
    rim_r=2.5,         # PROVISIONAL: mm from the axis to the nostril's rim: an opening 5 mm wide and 9 long. The base's width less
                       # the columella and two alae leaves about 6 mm a side (al-al 28.3 here; columella about 6, ala about 5, Farkas)
    depth=7.0,         # PROVISIONAL: mm the floor of the cavity is carried up past the pit the face already has (2.7 mm): far
                       # enough that no floor shows from below or in front. The vestibule itself runs about 15 mm (textbook)
    up=[0.0, 1.0, -0.35],      # PROVISIONAL: the passage's direction: up and back
    lip=1.2,           # mm outside the rim over which the skin rolls into the cavity (a rounded rim, not a cut edge)
    lip_in=0.5, fair_n=20, grade_from=7.0,
    # the ala (stage `ala`): a convex lobe over the nostril, framed above by the crescent alar groove, which deepens toward
    # the cheek (plasticsurgerykey, Reconstruction of Alar Defects). The solved face's wing stopped at the nostril's rim:
    # above it the side wall ran as one plain ramp (sections 9 to 15 mm over the subnasale)
    # the face cut away from the nose (stage `carve`), in the carver's order: the cheek plane beside the nose lowered, the
    # cut carried up toward the eye socket and down into the smile line; the wing is what is left standing (Enlow,
    # Carving a Nose, Woodcarving Illustrated; Geisler-Moroder, Carving the Head in the Classic European Tradition)
    carve_u=[0.0, 1.5, 3.5, 6.0, 9.0],      # (out to 13 mm still shortened the cheek's mound 22 mm off the midline to under 5 mm: S fail)      # mm outside the nose-to-cheek line
    carve_mm=[0.0, 0.5, 1.0, 0.4, 0.0],        # mm the skin is set back there: only the hollow beside the nose. The first sizes took
                       # 3.7 mm off 30 mm out as well and sank the cheek's mound at the pupil line (under_eye_cuts: S fail, 3.7 mm
                       # off the accepted face), so the mound is left. 1.0 (and the 3.7 not used) are the sculpt study's reference
                       # less this face, 20 and 30 mm off the midline in the wing's rows (12.3 and 19.0 mm behind the subnasale
                       # against 11.3 and 15.3: docs/faces/sculpt-study.md). These move 1.5 mm either way with where the subnasale is
                       # read on the columella's foot (`sn2`). The rest is PROVISIONAL: nothing at the line itself, none by the cheekbone
    carve_rows=[-14.0, 0.0, 13.0, 30.0],      # mm over the subnasale: none, full, full, none. It ends 14 mm under the eyes' centre,
                       # short of the lid-cheek seam (8 to 24 mm below, under_eye_cuts.py), so the under-eye S is not cut
    carve_line=[[-14.0, 22.0], [0.0, 16.0], [4.0, 15.0], [24.0, 15.5], [32.0, 12.5], [40.0, 10.0]],      # (mm over sn, mm off the
                       # midline): the nose-to-cheek line as measured on this face row by row (the deepest concave point), and
                       # below the nose the smile line running out toward the mouth's corner (ch-ch 50, Farkas)
    socket_cut=0.3, socket_w=3.0,      # PROVISIONAL: mm deep and wide, the side cut carried on up to the socket's inner corner. 0.8, with the
                       # wing's groove on top, took the skin 18 mm off the midline more than 1.5 mm off the accepted face (under_eye_cuts)
    groove_d=15.0,     # PROVISIONAL: mm along the skin from the nostril's axis to the groove: 6 mm through the rim to the outer
                       # wall, plus a lobule 9 mm tall (no measured lobule height found; the lateral crus over it is 12 mm tall)
    groove_out=6.0,    # PROVISIONAL: mm, the groove's outer flank: the side wall above and the cheek beside take the change up over this
                       # width, so the groove is the foot of a long slope and not a trench (John: spread it up and to the sides)
    relax_n=40,        # rounds the patch's points slide along the finished skin to even out their spacing (stage `relax`)
    groove_w=2.4,      # PROVISIONAL: mm, the groove's half-width
    groove_front=0.3, groove_back=0.9,      # PROVISIONAL: mm deep at the tip's end and at the cheek's end (it deepens posteriorly). Round 1 (0.5 to 1.5 deep, 1.6 wide) cut an undercut 1 mm over and read as a hard ridge
    lobe=0.0,   # was 1.2: a lobe pushed outward. Carvers never add the wing, they lower the face beside it (stage `carve`)
    _lobe_was=1.2,          # mm the lobe swells at its fullest: flare stays under 2 mm past the wing's insertion (Silver, in Entokey,
                       # Management of the Alar Base)
        # mm the rim's roll is drawn in      # the direction the zone is flattened along: from below and in front, so base and wings are both seen
)


def load(geo):
    d = json.load(open(geo)); V = np.array(d['nt']['v'], float).reshape(-1, 3) * MM; F = np.array(d['nt']['f']).reshape(-1, 3)
    ey = float(np.mean([np.array(e['v'], float).reshape(-1, 3)[:, 1].mean() * MM for e in d['eyes']]))
    return d, V, F, ey


def profile(V, F, ey):
    """the midline's landmarks from the front: tip (most forward), subnasale (where the columella turns into the lip)"""
    import trimesh
    m = trimesh.Trimesh(V, F, process=False); ys = np.arange(ey - 70, ey + 20, 0.25)
    loc, ri, _ = _fast.rays(m.vertices, m.faces, np.c_[np.zeros_like(ys), ys, np.full_like(ys, 400.0)], np.tile([0, 0, -1.0], (len(ys), 1)), multiple_hits=False, mesh=m)
    z = np.full(len(ys), np.nan); z[ri] = loc[:, 2]
    it = int(np.nanargmax(np.where((ys < ey - 20) & (ys > ey - 60), z, np.nan)))
    below = np.where((ys < ys[it] - 3) & (ys > ys[it] - 20))[0]; dz = np.gradient(z, ys); i_sn = below[np.nanargmax(np.gradient(dz, ys)[below])]      # the sharpest turn under the tip
    # sn2: the columella's foot, where its steep fall under the tip eases to under 1 mm per mm (the lip begins). `sn`
    # above lands on the columella's slope, 3 mm higher and 3 mm proud; the pits and the field were built on it and keep it
    j = it - 1
    while j > 0 and not dz[j] > 2.0: j -= 1      # (down to the steep fall)
    while j > 0 and not dz[j] < 1.0: j -= 1      # (and on to where it eases)
    return dict(tip=[float(ys[it]), float(z[it])], sn=[float(ys[i_sn]), float(z[i_sn])], sn2=[float(ys[j]), float(z[j])])


def pits(V, F, lm, P):
    import trimesh
    from scipy.ndimage import grey_opening, label
    m = trimesh.Trimesh(V, F, process=False); h = 0.2
    xs = np.arange(-22, 22 + 1e-9, h); zs = np.arange(lm['sn'][1] - 6, lm['tip'][1] + 1, h); X, Z = np.meshgrid(xs, zs)
    o = np.c_[X.ravel(), np.full(X.size, lm['sn'][0] - 30.0), Z.ravel()]
    loc, ri, _ = _fast.rays(m.vertices, m.faces, o, np.tile([0, 1.0, 0], (len(o), 1)), multiple_hits=False, mesh=m)
    H = np.full(X.size, np.nan); H[ri] = loc[:, 1]; H = H.reshape(X.shape); ok = np.isfinite(H); Hf = np.where(ok, H, np.nanmax(H))
    base = grey_opening(Hf, size=int(P['open_mm'] / h)); pit = (Hf - base > P['pit_min']) & ok & (Hf < lm['tip'][0] + 2)
    lab, n = label(pit); out = []
    for sgn in (-1, 1):
        best = None
        for k in range(1, n + 1):
            mk = lab == k; cx = X[mk].mean()
            if np.sign(cx) == sgn and abs(cx) > 2 and (best is None or mk.sum() > best.sum()): best = mk
        q = np.c_[X[best], Z[best]]; c = q.mean(0); w, U = np.linalg.eigh(np.cov((q - c).T)); ax = U[:, 1]; t = (q - c) @ ax
        out.append(dict(side=sgn, centre=c.tolist(), axis=ax.tolist(), half_len=float(np.percentile(np.abs(t), 95)), half_wid=float(np.percentile(np.abs((q - c) @ U[:, 0]), 95)),
                        depth=float((Hf - base)[best].max()), area=float(best.sum() * h * h), y=float(Hf[best].max())))
    return out


def field(V, F, pt, lm):
    """mm along the surface from each nostril's axis"""
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    m = trimesh.Trimesh(V, F, process=False); E = m.edges_unique; L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    G = coo_matrix((np.r_[L, L], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(len(V), len(V))).tocsr()
    D = []
    for p in pt:
        c, ax = np.array(p['centre']), np.array(p['axis']); t = np.linspace(-0.6 * p['half_len'], 0.6 * p['half_len'], 15); q = c + t[:, None] * ax
        loc, ri, ti = _fast.rays(m.vertices, m.faces, np.c_[q[:, 0], np.full(len(q), lm['sn'][0] - 30.0), q[:, 1]], np.tile([0, 1.0, 0], (len(q), 1)), multiple_hits=False, mesh=m)
        seeds = np.unique(F[ti][np.arange(len(ti)), np.argmin(np.linalg.norm(V[F[ti]] - loc[:, None], axis=2), axis=1)])
        D.append(dijkstra(G, indices=seeds, min_only=True, limit=40.0))
    return np.array(D)


def in_poly(poly, q):
    """points inside a closed polygon (crossings of a ray to +x)"""
    a, b = poly, np.roll(poly, -1, axis=0); ins = np.zeros(len(q), bool)
    for (x0, y0), (x1, y1) in zip(a, b):
        c = (y0 > q[:, 1]) != (y1 > q[:, 1])
        with np.errstate(divide='ignore', invalid='ignore'):
            ins ^= c & (q[:, 0] < (x1 - x0) * (q[:, 1] - y0) / (y1 - y0) + x0)
    return ins


def remesh(V, F, D, P):
    import triangle
    d = D.min(0); cell = D.argmin(0); view = np.array(P['view'], float); view /= np.linalg.norm(view)
    zone = (d[F] < P['reach']).any(1); Fz = F[zone]
    # the zone as one piece with one rim
    import trimesh
    comp = trimesh.graph.connected_components(trimesh.Trimesh(V, Fz, process=False).face_adjacency, nodes=np.arange(len(Fz)))
    big = max(comp, key=len); keep_z = np.zeros(len(Fz), bool); keep_z[big] = True
    zone_idx = np.where(zone)[0][keep_z]; Fz = F[zone_idx]
    # the rim: edges used by one zone triangle, walked into a loop
    ed = np.sort(np.r_[Fz[:, [0, 1]], Fz[:, [1, 2]], Fz[:, [2, 0]]], axis=1); ue, cnt = np.unique(ed, axis=0, return_counts=True); rim = ue[cnt == 1]
    rim_v = np.unique(rim); nxt = {}
    for a, b in rim: nxt.setdefault(a, []).append(b); nxt.setdefault(b, []).append(a)
    seen = set(); polys = []
    for s0 in rim_v:
        if s0 in seen: continue
        loop = [s0]; seen.add(s0); cur = s0
        while True:
            nb = [x for x in nxt[cur] if x not in seen]
            if not nb: break
            cur = nb[0]; loop.append(cur); seen.add(cur)
        polys.append(loop)
    if len(polys) != 1: raise RuntimeError('the zone has %d rims: it must be a disc' % len(polys))
    # flat coordinates: Tutte's embedding, the rim on a circle by its length, every inner point at its neighbours' mean.
    # (Seen along one direction, tried first, the pits' steep walls came out as slivers: streaks inside each nostril.)
    from scipy.sparse import coo_matrix, identity
    from scipy.sparse.linalg import spsolve
    loop = np.array(polys[0]); Ll = np.linalg.norm(V[np.roll(loop, -1)] - V[loop], axis=1); th = 2 * np.pi * np.r_[0, np.cumsum(Ll)[:-1]] / Ll.sum()
    zv = np.unique(Fz); loc_ = -np.ones(len(V), int); loc_[zv] = np.arange(len(zv)); n = len(zv)
    A = coo_matrix((np.ones(2 * len(ue)), (np.r_[loc_[ue[:, 0]], loc_[ue[:, 1]]], np.r_[loc_[ue[:, 1]], loc_[ue[:, 0]]])), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel(); onrim = np.zeros(n, bool); onrim[loc_[loop]] = True
    Uz = np.zeros((n, 2)); Uz[loc_[loop]] = np.c_[np.cos(th), np.sin(th)] * 30.0
    Lm = (identity(n).multiply(deg[:, None]) - A).tocsr(); inn = np.where(~onrim)[0]; rb = np.where(onrim)[0]
    rhs = -(Lm[inn][:, rb] @ Uz[rb]); Uz[inn] = np.stack([spsolve(Lm[inn][:, inn].tocsc(), rhs[:, c_]) for c_ in range(2)], 1)
    U = np.zeros((len(V), 2)); U[zv] = Uz
    area2 = (U[Fz[:, 1], 0] - U[Fz[:, 0], 0]) * (U[Fz[:, 2], 1] - U[Fz[:, 0], 1]) - (U[Fz[:, 1], 1] - U[Fz[:, 0], 1]) * (U[Fz[:, 2], 0] - U[Fz[:, 0], 0])
    flipped = float((np.sign(area2) != np.sign(np.median(area2))).mean())
    # the loops: iso-lines of each nostril's distance, in its own cell, cut from the zone's triangles
    pts = []; loops = 0; ekey = lambda a, b: (min(a, b), max(a, b))
    for k in range(len(D)):
        dk = D[k]; other = np.delete(D, k, axis=0).min(0) if len(D) > 1 else np.full(len(dk), np.inf)
        # loops 'ring' apart out to grade_from, then widening to 3 rings at the reach, so the patch meets the old
        # mesh (edges 1.5 to 2 mm) at its own spacing: fine loops against coarse old points left long teeth at the
        # rim, which shaded as a ragged edge along the wing's base
        levs = []; lev = P['ring']
        while lev < P['reach'] - 0.5 * P['ring']:
            st = P['ring'] * (1 + 2 * max(0.0, (lev - P['grade_from']) / (P['reach'] - P['grade_from']))); levs.append((lev, st)); lev += st
        for lev, st in levs:
            # each crossed triangle gives one segment between two of its edges: chained edge to edge, the iso-line comes
            # out in order (sorting its points by angle, tried first, tangled wherever a loop was not round)
            s_ = dk[Fz] - lev; crossed = (s_.min(1) < 0) & (s_.max(1) > 0); link = {}; pos = {}
            for f in Fz[crossed]:
                ends = []
                for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                    da, db = dk[a] - lev, dk[b] - lev
                    if da * db < 0:
                        key = ekey(a, b)
                        if key not in pos:
                            t = da / (da - db); oth = other[a] * (1 - t) + other[b] * t
                            pos[key] = (np.r_[V[a] * (1 - t) + V[b] * t, U[a] * (1 - t) + U[b] * t], oth > lev)      # (kept only in this nostril's own cell)
                        ends.append(key)
                if len(ends) == 2: link.setdefault(ends[0], []).append(ends[1]); link.setdefault(ends[1], []).append(ends[0])
            seen = set()
            for start in sorted(link, key=lambda q: len(link[q])):      # open chains first (their ends have one link)
                if start in seen: continue
                chain = [start]; seen.add(start); cur = start
                while True:
                    nb = [q for q in link[cur] if q not in seen]
                    if not nb: break
                    cur = nb[0]; chain.append(cur); seen.add(cur)
                closed = len(chain) > 2 and chain[0] in link[chain[-1]]
                q = np.array([pos[c][0] for c in chain]); own = np.array([pos[c][1] for c in chain])
                # the runs of the chain inside this nostril's cell, each resampled by length along the surface
                runs = []; cur_run = []
                for i_, o_ in enumerate(own):
                    if o_: cur_run.append(i_)
                    elif cur_run: runs.append(cur_run); cur_run = []
                if cur_run: runs.append(cur_run)
                if closed and len(runs) > 1 and own[0] and own[-1]: runs[0] = runs.pop() + runs[0]
                for r_ in runs:
                    qq = q[r_]; whole = closed and len(r_) == len(q)
                    if whole: qq = np.r_[qq, qq[:1]]
                    if len(qq) < 2: continue
                    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(qq[:, :3], axis=0), axis=1))]
                    n = max(int(round(L[-1] / st)), 3 if whole else 1); tt = np.linspace(0, L[-1], n + 1)[:-1 if whole else None]
                    pts.append(np.c_[np.stack([np.interp(tt, L, qq[:, c_]) for c_ in range(5)], 1), np.full(len(tt), lev)]); loops += 1      # (each point keeps its loop's distance: the cavity moves whole loops)
    seeds = np.where((d < 1e-9))[0]; pts.append(np.c_[V[seeds], U[seeds], np.zeros(len(seeds))])
    new5 = np.concatenate(pts); new = new5[:, :3]
    # no new point nearer the rim than 0.6 ring, or to another new point than 0.5 ring
    from scipy.spatial import cKDTree
    far = cKDTree(V[rim_v]).query(new)[0] > 1.0; new = new[far]; new5 = new5[far]
    order = np.arange(len(new)); tr = cKDTree(new); dead = np.zeros(len(new), bool)
    for i, j in tr.query_pairs(0.5 * P['ring']):
        if not dead[i] and not dead[j]: dead[max(i, j)] = True
    new = new[~dead]; new5 = new5[~dead]
    # triangulate in the flat: the rim's edges held, the new points inside
    rid = {v: i for i, v in enumerate(rim_v)}; pu = np.r_[U[rim_v], new5[:, 3:5]]
    seg = np.array([[rid[a], rid[b]] for a, b in rim])
    # the rim's order, to tell the inside: a point inside is any new point
    t = triangle.triangulate(dict(vertices=pu, segments=seg), 'p')
    T = t['triangles']; added = len(t['vertices']) - len(pu)
    # (the rim is a circle in the flat, so every triangle lies inside it)
    # lift the new points back onto the old surface (they are on it already: iso-line points lie on its edges)
    base = len(V); gid = np.r_[rim_v, base + np.arange(len(new))]
    if added: raise RuntimeError('the triangulation added %d points on the rim' % added)
    Fn = gid[T]
    # winding as the old zone's, read in the flat (where neither mesh folds): by the view's direction, tried first, the
    # pits' walls, which face away from it, were turned inside out
    Vn = np.r_[V, new]; pv = t['vertices']
    a_new = (pv[T[:, 1], 0] - pv[T[:, 0], 0]) * (pv[T[:, 2], 1] - pv[T[:, 0], 1]) - (pv[T[:, 1], 1] - pv[T[:, 0], 1]) * (pv[T[:, 2], 0] - pv[T[:, 0], 0])
    wrong = np.sign(a_new) != np.sign(np.median(area2)); Fn[wrong] = Fn[wrong][:, ::-1]
    # the new points lie on the old triangles, and where those are coarse (2 mm on the tip) the fine patch showed their
    # facets as lumps in clay. The new points are relaxed toward their neighbours' mean, rim and old points held
    # (Taubin's pair of steps, so the surface does not shrink): smooth_n rounds
    nb_e = np.unique(np.sort(np.r_[Fn[:, [0, 1]], Fn[:, [1, 2]], Fn[:, [2, 0]]], axis=1), axis=0); free = np.arange(len(V), len(Vn))
    from scipy.sparse import coo_matrix as _coo
    Aadj = _coo((np.ones(2 * len(nb_e)), (np.r_[nb_e[:, 0], nb_e[:, 1]], np.r_[nb_e[:, 1], nb_e[:, 0]])), shape=(len(Vn), len(Vn))).tocsr()[free]
    dg = np.asarray(Aadj.sum(1)).ravel()[:, None]
    for _ in range(P['smooth_n']):
        for lam in (0.5, -0.53):
            Vn[free] += lam * (Aadj @ Vn / dg - Vn[free])
    new = Vn[len(V):]
    Fn, flips = delaunay_flips(Vn, Fn)
    keepF = np.ones(len(F), bool); keepF[zone_idx] = False
    return dict(V=Vn, F=np.r_[F[keepF], Fn], n_new=len(new), loops=loops, zone_tris=int(len(Fz)), new_tris=int(len(Fn)), flat_flipped_share=flipped, rims=1, delaunay_flips=flips,
                new_from=int(keepF.sum()), d=np.r_[d, new5[:, 5]])


def delaunay_flips(V, T, passes=12):
    """edges of the patch flipped until it is Delaunay on the surface itself (an edge is flipped when the two angles
    facing it add up to more than a half turn: Lawson 1977, on the surface as in Bobenko and Springborn 2007). The
    patch is triangulated in its flat map, which stretches it, so triangles good in the flat came out as slivers on
    the nose and their normals shaded as beads and ticks. Edges on the patch's border have one triangle and stay."""
    T = T.copy(); total = 0
    def ang(a, b, c):      # the angle at c facing edge ab
        u = V[a] - V[c]; w = V[b] - V[c]; return np.arccos(np.clip(u @ w / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-30), -1, 1))
    for _ in range(passes):
        em = {}
        for ti, (a, b, c) in enumerate(T):
            for u, w, o in ((a, b, c), (b, c, a), (c, a, b)): em.setdefault((min(u, w), max(u, w)), []).append((ti, u, w, o))
        touched = set(); n = 0
        for key, lst in em.items():
            if len(lst) != 2: continue
            (t1, a, b, c), (t2, _, _, dd) = lst
            if t1 in touched or t2 in touched or (min(c, dd), max(c, dd)) in em: continue
            if ang(a, b, c) + ang(a, b, dd) > np.pi + 1e-6:
                n1 = np.cross(V[dd] - V[a], V[c] - V[a]); n2 = np.cross(V[b] - V[dd], V[c] - V[dd]); n0 = np.cross(V[b] - V[a], V[c] - V[a])
                if n1 @ n0 <= 0 or n2 @ n0 <= 0: continue      # (never a flip that folds the surface)
                T[t1] = (a, dd, c); T[t2] = (dd, b, c); touched.update((t1, t2)); n += 1
        total += n
        if not n: break
    return T, total


def ala(V, F, d, n_new, pt, P):
    """the wing as a lobe with its groove: the patch's loops round each nostril are the lines the lobe and the groove
    follow, so both are moved along the skin's normal as functions of a loop's distance from the nostril's axis. Nothing
    on the columella's side of a nostril, nor toward the tip, moves."""
    import trimesh
    V2 = fair(V, F, n_new, P['fair_n']); N = trimesh.Trimesh(V2, F, process=False).vertex_normals
    sm = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
    new = np.arange(len(V) - n_new, len(V)); out = np.zeros(len(V))
    for p in pt:
        sg = p['side']; cx, cz = p['centre']; mine = new[np.sign(V2[new, 0]) == sg]; x = sg * (V2[mine, 0] - cx); z = V2[mine, 2]; dm = d[mine]
        lat = sm(x, 0.0, 3.0) * (1 - sm(z, cz + 1.5, cz + 6.5))      # (outside the nostril's middle, and fading toward the tip)
        back = 1 - sm(z, cz - 10.0, cz)      # (1 at the cheek's end, 0 by the nostril's middle)
        g = (P['groove_front'] + (P['groove_back'] - P['groove_front']) * back) * np.exp(-0.5 * ((dm - P['groove_d']) / np.where(dm > P['groove_d'], P['groove_out'], P['groove_w'])) ** 2)
        t = np.clip((dm - 6.0) / (P['groove_d'] - P['groove_w'] - 6.0), 0, 1); lobe = P['lobe'] * np.sin(np.pi * t) ** 2      # (from the outer wall at the rim to the groove's lip)
        out[mine] = lat * (lobe - g)
    V2 = fair(V2 + N * out[:, None], F, n_new, 4)      # (the lobe's and groove's edges eased)
    return dict(V=V2, moved=int((np.abs(out) > 0.05).sum()), out_max=float(out.max()), in_max=float(-out.min()))


def carve(V, sn, P):
    """the cheek plane lowered beside the nose: every point of the face outside the nose-to-cheek line is set back
    (along -z) by a depth that depends on how far outside the line it lies and on its row. The nose's own wall, inside
    the line, does not move, so the cut reads as a stop cut on the nose's side and a long slope on the cheek's."""
    from scipy.interpolate import PchipInterpolator
    sm = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
    h = V[:, 1] - sn[0]; ln = np.array(P['carve_line']); xw = PchipInterpolator(ln[:, 0], ln[:, 1], extrapolate=False)(np.clip(h, ln[0, 0], ln[-1, 0]))
    u = np.abs(V[:, 0]) - xw; r = P['carve_rows']
    A = PchipInterpolator(P['carve_u'], P['carve_mm'])(np.clip(u, P['carve_u'][0], P['carve_u'][-1]))
    wy = sm(h, r[0], r[1]) * (1 - sm(h, r[2], r[3]))
    sock = P['socket_cut'] * np.exp(-0.5 * ((u - 2.0) / P['socket_w']) ** 2) * sm(h, r[2] - 4, r[2] + 4) * (1 - sm(h, r[3] - 8, r[3]))      # (it stops with the rest, under the lids: the accepted eye is not cut)
    front = V[:, 2] > sn[1] - 45      # (the face only, not the back of the head)
    s = np.where(front, A * wy + sock, 0.0); V2 = V.copy(); V2[:, 2] -= s
    return dict(V=V2, moved=int((s > 0.05).sum()), max=float(s.max()), top_y=float(V[s > 0.05, 1].max()))


def relax(V, F, occ, n_new, new_from, n):
    """the stretch spread out: carrying the loops up into the cavities and out over the lobe left the triangles there
    3 to 8 times longer than they were cut, with the rest of the patch untouched. Each of the patch's points is moved
    toward the middle of its neighbours and set back on the finished skin (the shape does not change), so points from
    the side wall and the cheek slide in and every part of the patch carries a share of the stretch. The cavity's shade
    is read again where each point comes to rest."""
    import trimesh
    from scipy.sparse import coo_matrix
    T = F[new_from:]; ref = trimesh.Trimesh(V.copy(), T, process=False); V2 = V.copy(); free = np.arange(len(V) - n_new, len(V))
    E = np.unique(np.sort(np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], axis=1), axis=0)
    A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(len(V), len(V))).tocsr()[free]
    dg = np.asarray(A.sum(1)).ravel()[:, None]; tid = None
    for _ in range(n):
        q = V2[free] + 0.5 * (A @ V2 / dg - V2[free]); cp, _d, tid = trimesh.proximity.closest_point(ref, q); V2[free] = cp
    occ2 = occ.copy()
    if tid is not None:
        b = trimesh.triangles.points_to_barycentric(ref.triangles[tid], V2[free]); occ2[free] = (occ[T[tid]] * b).sum(1)
    return dict(V=V2, occ=occ2, slid_p95=float(np.percentile(np.linalg.norm(V2[free] - V[free], axis=1), 95)))


def stretch(V0, V1, T):
    """the larger stretch of each patch triangle between two shapes (the deformation's larger singular value)"""
    def fr(V):
        a = V[T[:, 1]] - V[T[:, 0]]; b = V[T[:, 2]] - V[T[:, 0]]; e1 = a / np.linalg.norm(a, axis=1)[:, None]; n = np.cross(a, b); n /= np.linalg.norm(n, axis=1)[:, None]; e2 = np.cross(n, e1)
        return np.stack([np.stack([(a * e1).sum(1), (b * e1).sum(1)], 1), np.stack([(a * e2).sum(1), (b * e2).sum(1)], 1)], 1)
    s = np.linalg.svd(fr(V1) @ np.linalg.inv(fr(V0)), compute_uv=False)[:, 0]
    return dict(median=float(np.median(s)), p95=float(np.percentile(s, 95)), p99=float(np.percentile(s, 99)), max=float(s.max()), over_1_5=int((s > 1.5).sum()), over_3=int((s > 3).sum()))


def fair(V, F, n_new, n):
    """the patch's own points relaxed, rim and old points held, with Taubin's pair of steps so that the base keeps its
    volume: the solved face's sill and wing base carry lumps 1 to 2 mm across (the old nose's ray-built nostril)"""
    from scipy.sparse import coo_matrix
    V2 = V.copy(); E = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1), axis=0); free = np.arange(len(V) - n_new, len(V))
    A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(len(V), len(V))).tocsr()[free]
    dg = np.asarray(A.sum(1)).ravel()[:, None]
    for _ in range(n):
        for lam in (0.5, -0.53): V2[free] += lam * (A @ V2 / dg - V2[free])
    return V2


def cavity(V, F, d, n_new, P):
    """the inner loops carried up into the nose: each nostril a real cavity with a rolled rim. Only points within
    rim_r + lip of a nostril's axis move, so nothing outside the nose base changes."""
    up = np.array(P['up'], float); up /= np.linalg.norm(up); V2 = V.copy()
    inside = d < P['rim_r']; t = np.clip(d / P['rim_r'], 0, 1)
    bowl = P['depth'] * (1 - t ** 2.5)      # (a steep wall and a rounded floor)
    V2[inside] += up * bowl[inside][:, None]
    roll = (d >= P['rim_r']) & (d < P['rim_r'] + P['lip']); u = (d[roll] - P['rim_r']) / P['lip']
    V2[roll] += up * (P['lip_in'] * (1 - u) ** 2)[:, None]
    # shade inside the cavity: a point on the floor of a round hole of radius r at depth h sees the fraction
    # r^2 / (r^2 + h^2) of the open sky (the form factor of a disc from a point on its axis: Howell, A Catalog of
    # Radiation Heat Transfer Configuration Factors, B-11). The page multiplies its skin colour by it.
    occ = np.ones(len(V)); occ[inside] = P['rim_r'] ** 2 / (P['rim_r'] ** 2 + bowl[inside] ** 2)
    return dict(V=V2, occ=occ, moved=int(inside.sum() + roll.sum()), inside=int(inside.sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('geo'); ap.add_argument('out'); ap.add_argument('--cache', default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); cache = a.cache or os.path.join(a.out, 'cache'); P = PATCH
    d, V, F, ey = load(a.geo); kg = [sc.arr_key(V) if hasattr(sc, 'arr_key') else str(V.shape) + str(float(V.sum())), len(F)]
    lm = sc.cached(cache, 'profile', [kg, sc.fn_key(profile)], lambda: profile(V, F, ey))
    pt = sc.cached(cache, 'pits', [kg, sc.fn_key(pits), P['pit_min'], P['open_mm']], lambda: pits(V, F, lm, P))
    D = sc.cached(cache, 'field', [kg, sc.fn_key(field), pt], lambda: field(V, F, pt, lm))
    R = sc.cached(cache, 'remesh', [kg, sc.fn_key(remesh), sc.fn_key(delaunay_flips), pt, P], lambda: remesh(V, F, D, P))
    d['nt']['v'] = (R['V'] / MM).ravel().round(7).tolist(); d['nt']['f'] = R['F'].ravel().tolist()
    _fast.dump(d, os.path.join(a.out, 'geo-flow.json'))
    A = sc.cached(cache, 'ala', [kg, sc.fn_key(ala), sc.fn_key(fair), sc.fn_key(field), sc.fn_key(remesh), sc.fn_key(delaunay_flips), pt, P], lambda: ala(R['V'], R['F'], R['d'], R['n_new'], pt, P))
    if os.environ.get('NOSE_NO_ALA'): A = dict(V=fair(R['V'], R['F'], R['n_new'], P['fair_n']), moved=0)      # (for a before and after)
    C = sc.cached(cache, 'cavity', [kg, sc.fn_key(cavity), sc.fn_key(ala), sc.fn_key(fair), sc.fn_key(field), sc.fn_key(remesh), sc.fn_key(delaunay_flips), pt, P, bool(os.environ.get('NOSE_NO_ALA'))], lambda: cavity(A['V'], R['F'], R['d'], R['n_new'], P))
    X = sc.cached(cache, 'relax', [kg, sc.fn_key(relax), sc.fn_key(cavity), sc.fn_key(ala), sc.fn_key(fair), sc.fn_key(field), sc.fn_key(remesh), sc.fn_key(delaunay_flips), pt, P, bool(os.environ.get('NOSE_NO_ALA'))], lambda: relax(C['V'], R['F'], C['occ'], R['n_new'], R['new_from'], P['relax_n']))
    T = R['F'][R['new_from']:]; st = dict(before_relax=stretch(R['V'], C['V'], T), after_relax=stretch(R['V'], X['V'], T))
    if os.environ.get('NOSE_NO_RELAX'): X = C
    SN = profile(V, F, ey)['sn2']
    K = sc.cached(cache, 'carve', [kg, sc.fn_key(carve), sc.arr_key(X['V']) if hasattr(sc, 'arr_key') else float(X['V'].sum()), SN, P], lambda: carve(X['V'], SN, P))
    if not os.environ.get('NOSE_NO_CARVE'): X = dict(X, V=K['V'])
    d['nt']['v'] = (X['V'] / MM).ravel().round(7).tolist(); d['nt']['occ'] = X['occ'].round(4).tolist()
    _fast.dump(d, os.path.join(a.out, 'geo.json'))
    rep = dict(landmarks=lm, nostrils=pt, patch={k: v for k, v in R.items() if k not in ('V', 'F', 'd')}, ala={k: v for k, v in A.items() if k != 'V'}, cavity={k: v for k, v in C.items() if k not in ('V', 'occ')}, stretch=st, carve={k: v for k, v in K.items() if k != 'V'}, PATCH=P, seconds=sc.report())
    json.dump(rep, open(os.path.join(a.out, 'patch.json'), 'w'), indent=1, default=float); print(json.dumps(rep, indent=1, default=float))


if __name__ == '__main__':
    main()
