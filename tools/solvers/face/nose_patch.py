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
Writes OUTDIR/geo.json (the head with the patch), OUTDIR/patch.json (numbers and timings).
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', '..', 'hair'), HERE]
import stage_cache as sc      # noqa: E402

MM = 25.07      # mm per page unit (eye_face's frame: the eyeball's radius 12 mm)

PATCH = dict(
    pit_min=0.8,       # PROVISIONAL: mm a point of the base must stand over the opened baseline to count as nostril
    open_mm=9.0,       # the baseline's opening: wider than a nostril (5 to 7 mm across in the mesh), narrower than the base
    reach=11.0,        # PROVISIONAL: mm from a nostril's axis that its loops run: over the wing (ala about 5 mm thick, Farkas)
                       # and down its outside to the crease
    ring=0.5,          # mm between loops, and between points along a loop: the face mesh's own spacing at the nose base
    view=[0.0, -0.6, 0.8],      # the direction the zone is flattened along: from below and in front, so base and wings are both seen
)


def load(geo):
    d = json.load(open(geo)); V = np.array(d['nt']['v'], float).reshape(-1, 3) * MM; F = np.array(d['nt']['f']).reshape(-1, 3)
    ey = float(np.mean([np.array(e['v'], float).reshape(-1, 3)[:, 1].mean() * MM for e in d['eyes']]))
    return d, V, F, ey


def profile(V, F, ey):
    """the midline's landmarks from the front: tip (most forward), subnasale (where the columella turns into the lip)"""
    import trimesh
    m = trimesh.Trimesh(V, F, process=False); ys = np.arange(ey - 70, ey + 20, 0.25)
    loc, ri, _ = m.ray.intersects_location(np.c_[np.zeros_like(ys), ys, np.full_like(ys, 400.0)], np.tile([0, 0, -1.0], (len(ys), 1)), multiple_hits=False)
    z = np.full(len(ys), np.nan); z[ri] = loc[:, 2]
    it = int(np.nanargmax(np.where((ys < ey - 20) & (ys > ey - 60), z, np.nan)))
    below = np.where((ys < ys[it] - 3) & (ys > ys[it] - 20))[0]; dz = np.gradient(z, ys); i_sn = below[np.nanargmax(np.gradient(dz, ys)[below])]      # the sharpest turn under the tip
    return dict(tip=[float(ys[it]), float(z[it])], sn=[float(ys[i_sn]), float(z[i_sn])])


def pits(V, F, lm, P):
    import trimesh
    from scipy.ndimage import grey_opening, label
    m = trimesh.Trimesh(V, F, process=False); h = 0.2
    xs = np.arange(-22, 22 + 1e-9, h); zs = np.arange(lm['sn'][1] - 6, lm['tip'][1] + 1, h); X, Z = np.meshgrid(xs, zs)
    o = np.c_[X.ravel(), np.full(X.size, lm['sn'][0] - 30.0), Z.ravel()]
    loc, ri, _ = m.ray.intersects_location(o, np.tile([0, 1.0, 0], (len(o), 1)), multiple_hits=False)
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
        loc, ri, ti = m.ray.intersects_location(np.c_[q[:, 0], np.full(len(q), lm['sn'][0] - 30.0), q[:, 1]], np.tile([0, 1.0, 0], (len(q), 1)), multiple_hits=False)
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
        for lev in np.arange(P['ring'], P['reach'] - 0.5 * P['ring'], P['ring']):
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
                    n = max(int(round(L[-1] / P['ring'])), 3 if whole else 1); tt = np.linspace(0, L[-1], n + 1)[:-1 if whole else None]
                    pts.append(np.stack([np.interp(tt, L, qq[:, c_]) for c_ in range(5)], 1)); loops += 1
    seeds = np.where((d < 1e-9))[0]; pts.append(np.c_[V[seeds], U[seeds]])
    new5 = np.concatenate(pts); new = new5[:, :3]
    # no new point nearer the rim than 0.6 ring, or to another new point than 0.5 ring
    from scipy.spatial import cKDTree
    far = cKDTree(V[rim_v]).query(new)[0] > 0.6 * P['ring']; new = new[far]; new5 = new5[far]
    order = np.arange(len(new)); tr = cKDTree(new); dead = np.zeros(len(new), bool)
    for i, j in tr.query_pairs(0.5 * P['ring']):
        if not dead[i] and not dead[j]: dead[max(i, j)] = True
    new = new[~dead]; new5 = new5[~dead]
    # triangulate in the flat: the rim's edges held, the new points inside
    rid = {v: i for i, v in enumerate(rim_v)}; pu = np.r_[U[rim_v], new5[:, 3:]]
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
    keepF = np.ones(len(F), bool); keepF[zone_idx] = False
    return dict(V=Vn, F=np.r_[F[keepF], Fn], n_new=len(new), loops=loops, zone_tris=int(len(Fz)), new_tris=int(len(Fn)), flat_flipped_share=flipped, rims=1,
                new_from=int(keepF.sum()), d=np.r_[d, np.full(len(new), np.nan)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('geo'); ap.add_argument('out'); ap.add_argument('--cache', default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); cache = a.cache or os.path.join(a.out, 'cache'); P = PATCH
    d, V, F, ey = load(a.geo); kg = [sc.arr_key(V) if hasattr(sc, 'arr_key') else str(V.shape) + str(float(V.sum())), len(F)]
    lm = sc.cached(cache, 'profile', [kg, sc.fn_key(profile)], lambda: profile(V, F, ey))
    pt = sc.cached(cache, 'pits', [kg, sc.fn_key(pits), P['pit_min'], P['open_mm']], lambda: pits(V, F, lm, P))
    D = sc.cached(cache, 'field', [kg, sc.fn_key(field), pt], lambda: field(V, F, pt, lm))
    R = sc.cached(cache, 'remesh', [kg, sc.fn_key(remesh), pt, P], lambda: remesh(V, F, D, P))
    d['nt']['v'] = (R['V'] / MM).ravel().round(7).tolist(); d['nt']['f'] = R['F'].ravel().tolist()
    json.dump(d, open(os.path.join(a.out, 'geo.json'), 'w'))
    rep = dict(landmarks=lm, nostrils=pt, patch={k: v for k, v in R.items() if k not in ('V', 'F', 'd')}, PATCH=P, seconds=sc.report())
    json.dump(rep, open(os.path.join(a.out, 'patch.json'), 'w'), indent=1, default=float); print(json.dumps(rep, indent=1, default=float))


if __name__ == '__main__':
    main()
