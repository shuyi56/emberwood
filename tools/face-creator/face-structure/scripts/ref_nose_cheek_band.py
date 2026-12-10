# The band between the nose's side wall, the inner corner and the cheek, rebuilt (John 2026-12-10, third time: "the nose
# left photo side still has weird shadows", "make that fix alongside carving the fat properly").
# Cause (nose_side_line_v26.png): the eye's fine patch is stitched to the coarse head here, and the stitched band is a
# dense, poor mesh (edge 0.42 vs 1.04 mm, quality 0.52 vs 0.68, slivers) whose triangles kink against each other
# (dihedral p95 8.1 vs 2.4 deg); every fill moved the points and kept the kinks. Here:
#  1. the band is seen along its mean normal (a height field there) and its points are relaxed in that plane and the
#     triangles flipped to Delaunay, so the triangles are even;
#  2. the surface is one field solved on a regular grid, the tri-Laplacian fill (C2 to its border, Botsch and Sorkine
#     2008) of the face round the band, computed on the right half and used for both, so the sides match and no
#     triangle's tilt is its own;
#  3. the deep medial cheek fat is carved inside the same solve as a smooth source, not a volume with an edge: medial to
#     the nasolabial fold, under the lid-cheek junction, against the nose's side (Rohrich and Pessa; PMC4174112: its
#     volume softens the tear trough and the nose-cheek corner in youth). 0.25 mL a side, centred 17 mm out and 99 up,
#     spread 5 x 7 mm: half the 0.5 mL filler dose for one medial compartment (PMC9007185, a case report), because 0.5
#     (peak 3.1 mm) made its own flank on the cheek side (the 2 mm turn at y 96 rose 9 -> 16 deg); 0.25 takes the corner's
#     worst turn 33 -> 26 deg and y 102 19 -> 12 with y 92-100 within 2 deg. EXPERIMENTAL size; the shape is the solve's.
#  The surface is the face's own, low-passed at 1 mm (moves under 0.45 mm): a fill over the whole band moved it 7 mm.
#   python3 ref_nose_cheek_band.py COMPOSED.npz OUT.npz [FAT_ML]
import numpy as np, sys, os, json, hashlib, time, trimesh, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.interpolate import griddata
from scipy.ndimage import map_coordinates
IN, OUT = sys.argv[1:3]; FAT = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25
P = dict(X=(9.0, 30.0), Y=(84.0, 112.0), LIDGAP=float(os.environ.get('BAND_LIDGAP', 2.5)), ZMIN=55.0, RES=0.2, K=3, SMOOTH=float(os.environ.get('BAND_SMOOTH', 1.0)), FATC=tuple(json.loads(os.environ.get('FATC', '[17.0, 99.0]'))), FATS=tuple(json.loads(os.environ.get('FATS', '[5.0, 7.0]'))), RELAX=int(os.environ.get('BAND_RELAX', 0)))
CACHE = os.environ.get('NOSECHEEK_CACHE', '/mnt/project-files/face-sculpt-study/cache/nosecheek'); os.makedirs(CACHE, exist_ok=True)
CODE = hashlib.sha1(open(__file__, 'rb').read()).hexdigest()[:10]
OPEN = None      # (the eye opening's loops, xy, set from the mesh's open edges)
def band(Q):
    """the band: the nose's side, the inner corner's under-skin and the medial cheek, up to LIDGAP mm from the eye's
    opening (v27 stopped at an ellipse 1.5-3 mm short of the lid and left the line's top in the stitch strip)"""
    x = np.abs(Q[:, 0]); y = Q[:, 1]
    m = (x > P['X'][0]) & (x < P['X'][1]) & (y > P['Y'][0]) & (y < P['Y'][1]) & (Q[:, 2] > P['ZMIN'])
    from matplotlib.path import Path
    from scipy.spatial import cKDTree
    t = cKDTree(OPEN); dd, _ = t.query(np.c_[x, y]); inside = Path(OPEN).contains_points(np.c_[x, y])
    return m & (dd > P['LIDGAP']) & ~inside
def _opening_bottom():
    o = OPEN[np.argsort(OPEN[:, 0])]; return o[:, 0], o[:, 1]
def frame(V, N, m):
    d = N[m].mean(0); d /= np.linalg.norm(d); e1 = np.cross([0, 1, 0], d); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1); return d, e1, e2
def flips(F, U, free_f, X=None):
    """Delaunay edge flips in the plane among the band's faces (each flip keeps both faces inside the band)"""
    F = F.copy()
    for it in range(20):
        E = {}
        for fi in np.nonzero(free_f)[0]:
            f = F[fi]
            for k in range(3):
                a, b = f[k], f[(k + 1) % 3]; E.setdefault((min(a, b), max(a, b)), []).append((fi, f[(k + 2) % 3]))
        n = 0; touched = set()
        for (a, b), l in list(E.items()):
            if len(l) != 2: continue
            (f1, c), (f2, d) = l
            if not (free_f[f1] and free_f[f2]): continue
            # (the Delaunay test on the 3D triangles: in the band's plane the steep skin near the lid is foreshortened, and
            # planar flips there made 480 slivers in 3D)
            S = X if X is not None else np.c_[U, np.zeros(len(U))]
            A, B, C, D = S[a], S[b], S[c], S[d]
            def ang(p, q, r): u = q - p; w = r - p; return np.arctan2(np.linalg.norm(np.cross(u, w)), u @ w)
            if ang(C, A, B) + ang(D, A, B) > np.pi + 1e-6:
                # the new diagonal c-d must make two positive triangles in the plane
                cr = lambda p, q, r: (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
                o = np.sign(cr(U[F[f1][0]], U[F[f1][1]], U[F[f1][2]]))
                t1 = (c, d, a) if np.sign(cr(U[c], U[d], U[a])) == o else (d, c, a)
                t2 = (d, c, b) if np.sign(cr(U[d], U[c], U[b])) == o else (c, d, b)
                if np.sign(cr(*[U[i] for i in t1])) != o or np.sign(cr(*[U[i] for i in t2])) != o: continue
                # (no flip onto an edge that already exists, and one flip per face per pass: the v27/v28 left side got two
                # duplicated triangles this way, the dark specks)
                if (min(c, d), max(c, d)) in E or f1 in touched or f2 in touched: continue
                touched.update((f1, f2)); E[(min(c, d), max(c, d))] = []
                F[f1] = t1; F[f2] = t2; n += 1
                for e in ((a, b),): pass
        if n == 0: break
    return F
if __name__ == '__main__':
    t0 = time.time(); d = dict(np.load(IN)); V = d['V'].astype(float); F = d['F'].copy()
    key = hashlib.sha1((open(IN, 'rb').read() if os.path.exists(IN) else b'') + json.dumps([P, FAT, CODE], default=str).encode()).hexdigest()[:16]
    cf = os.path.join(CACHE, 'band_' + key + '.npz')
    if os.path.exists(cf):
        c = np.load(cf); V2, F2 = c['V'], c['F']; st = 'cached'; rep = json.loads(str(c['rep']))
    else:
        N = trimesh.Trimesh(V, F, process=False).vertex_normals
        E_ = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1); ue, ce = np.unique(E_, axis=0, return_counts=True)
        ov = np.unique(ue[ce == 1]); ov = ov[(V[ov, 0] > 5) & (V[ov, 0] < 50) & (V[ov, 1] > 100) & (V[ov, 1] < 130) & (V[ov, 2] > 50)]
        cen = V[ov, :2].mean(0); ang_ = np.arctan2(V[ov, 1] - cen[1], V[ov, 0] - cen[0]); OPEN = V[ov[np.argsort(ang_)], :2]
        Qm = V.copy(); Qm[:, 0] = np.abs(Qm[:, 0]); inb = band(V)
        dn, e1, e2 = frame(V, N, inb & (V[:, 0] > 0))
        # stage A: the field, on the right half (x > 0), in the band's plane, with a 6 mm margin of known face round it
        # (the face round the band rasterised front-most along the band's normal, not scattered-interpolated: the lids'
        # rolled margins overlap in this view and the eye's opening has no skin, and an interpolant mixed and bridged them;
        # the first build moved the under-eye 6.7 mm)
        from zbuf import raster
        near = (V[:, 0] > 0) & (np.abs(V[:, 0] - 19) < 20) & (np.abs(V[:, 1] - 96) < 22) & (V[:, 2] > 45)
        fk = near[F].all(1); Pp = np.c_[V @ e1, V @ e2, V @ dn]
        ub = np.c_[V[inb & (V[:, 0] > 0)] @ e1, V[inb & (V[:, 0] > 0)] @ e2]
        lo = ub.min(0) - 4; hi = ub.max(0) + 4; r = P['RES']
        gu = np.arange(lo[0], hi[0], r) + r / 2; gv = np.arange(lo[1], hi[1], r) + r / 2; GU, GV = np.meshgrid(gu, gv)
        buf = np.full((len(gv), len(gu)), -1e9); lab = np.zeros(buf.shape, np.int8)
        raster(Pp, F[fk], gu[0] - r / 2, gu[-1] + r / 2, gv[0] - r / 2, gv[-1] + r / 2, r, buf, 1, lab)
        Hg = np.where(lab > 0, buf, np.nan)[::-1]      # (raster rows run from the top, v1, down)
        from scipy.spatial import cKDTree
        tb = cKDTree(ub); dd, _ = tb.query(np.c_[GU.ravel(), GV.ravel()])
        isb = (dd < 0.9).reshape(GU.shape) & np.isfinite(Hg)
        # every free cell must have three rings of real face round it (the operator reaches three cells)
        from scipy.ndimage import binary_erosion
        isb &= binary_erosion(np.isfinite(Hg) , iterations=4)
        h, w = GU.shape; n = h * w; idx = np.arange(n).reshape(h, w); ok = np.isfinite(Hg)
        I = []; J = []
        for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            a = idx[max(0, -di):h - max(0, di), max(0, -dj):w - max(0, dj)].ravel(); b = idx[max(0, di):h - max(0, -di), max(0, dj):w - max(0, -dj)].ravel()
            I.append(a); J.append(b)
        I = np.concatenate(I); J = np.concatenate(J); L = sp.csr_matrix((np.ones(len(I)), (I, J)), shape=(n, n)); L = L - sp.diags(np.asarray(L.sum(1)).ravel())
        A = L
        for _ in range(P['K'] - 1): A = L @ A
        A = A.tocsr(); z = np.nan_to_num(Hg.ravel()); fr = np.nonzero(isb.ravel())[0]; fx = np.nonzero(~isb.ravel())[0]
        lu = spl.splu(A[fr][:, fr].tocsc())
        # the surface itself: the face's own heights, low-passed at the triangles' scale (Gaussian, sigma SMOOTH mm), not
        # refilled: a fill over this 20 x 24 mm band replaced the cheek's own form and moved it up to 7 mm. Blended in over
        # the band's first 1.5 mm so its border does not step.
        from scipy.ndimage import gaussian_filter, distance_transform_edt
        okf = np.isfinite(Hg).astype(float); sg = P['SMOOTH'] / r
        hsm = gaussian_filter(np.nan_to_num(Hg), sg) / np.maximum(gaussian_filter(okf, sg), 1e-6)
        wb = np.clip(distance_transform_edt(isb) * r / 1.5, 0, 1); wb = wb * wb * (3 - 2 * wb)
        h0 = (np.where(np.isfinite(Hg), Hg, 0) * (1 - wb) + hsm * wb).ravel()
        # the fat: a smooth source inside the same operator, scaled to its volume (along the band's normal)
        fc = np.array([P['FATC'][0], P['FATC'][1], 0.0]); 
        # (the fat's centre in the plane: the band point nearest (x, y))
        pb = V[inb & (V[:, 0] > 0)]; j = np.argmin(np.hypot(pb[:, 0] - fc[0], pb[:, 1] - fc[1])); cu, cv = pb[j] @ e1, pb[j] @ e2
        src = np.exp(-0.5 * (((GU - cu) / P['FATS'][0]) ** 2 + ((GV - cv) / P['FATS'][1]) ** 2)).ravel()
        hs = np.zeros(n); hs[fr] = lu.solve(src[fr] * 1.0)
        vol1 = hs[fr].sum() * r * r; k = (FAT * 1000.0) / vol1 if FAT > 0 else 0.0
        hz = h0 + k * hs; Hf = np.where(ok, hz.reshape(h, w), np.nan)
        from scipy.ndimage import distance_transform_edt as _edt
        hz2 = hz.reshape(h, w); bad = ~np.isfinite(hz2) | ~np.isfinite(Hg); _, ii = _edt(bad, return_indices=True); hz_f = hz2[ii[0], ii[1]]
        # stage B: the band's points, both sides, relaxed in the plane and flipped, then put on the field
        V2 = V.copy(); F2 = F.copy(); rep = {}
        for s in (1, -1):
            M = np.array([s, 1, 1.0]); vb = np.nonzero(inb & (V[:, 0] * s > 0))[0]
            Uv = np.c_[(V * M) @ e1, (V * M) @ e2]      # (both sides in the right half's plane)
            ff = np.isin(F, vb).all(1)      # faces wholly in the band
            for it in range(P['RELAX']):
                E = np.r_[F2[ff][:, [0, 1]], F2[ff][:, [1, 2]], F2[ff][:, [2, 0]]]
                acc = np.zeros((len(V), 2)); cnt = np.zeros(len(V))
                np.add.at(acc, E[:, 0], Uv[E[:, 1]]); np.add.at(cnt, E[:, 0], 1); np.add.at(acc, E[:, 1], Uv[E[:, 0]]); np.add.at(cnt, E[:, 1], 1)
                # a point moves only if every face round it is in the band (the band's border ring stays)
                inner = np.zeros(len(V), bool); inner[vb] = True; bad = np.unique(F2[~ff & np.isin(F2, vb).any(1)]); inner[bad] = False
                mv = inner & (cnt > 0); Uv[mv] = 0.5 * Uv[mv] + 0.5 * acc[mv] / cnt[mv, None]
                if it % 10 == 9: F2 = flips(F2, Uv, ff, V)
            F2 = flips(F2, Uv, ff, V)
            # heights from the field
            gi = (Uv[vb, 1] - gv[0]) / r; gj = (Uv[vb, 0] - gu[0]) / r
            hv = map_coordinates(hz_f, [gi, gj], order=1)      # (linear: cubic rang where empty cells had been set to 0 and made specks)
            P3 = Uv[vb, 0:1] * e1 + Uv[vb, 1:2] * e2 + hv[:, None] * dn
            V2[vb] = P3 * M
            rep['moved_max_%+d' % s] = float(np.linalg.norm(V2[vb] - V[vb], axis=1).max())
        rep['fat_peak_mm'] = float((k * hs).max()); rep['fat_ml'] = FAT; rep['band_points'] = int(inb.sum())
        np.savez_compressed(cf, V=V2, F=F2, rep=json.dumps(rep)); st = round(time.time() - t0, 1)
    d['V'] = V2; d['F'] = F2; np.savez_compressed(OUT, **d); rep['stage'] = st; print(json.dumps(rep))
