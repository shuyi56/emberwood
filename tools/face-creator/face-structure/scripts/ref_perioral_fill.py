# The lower cheek's front beside the mouth, solved as one smooth surface (John 2026-12-10, "the shadows should be smooth
# white curves on the front", "something missing there"). The creator's surface here carries a groove from the mouth
# corner down to the jaw (z'' up to +0.08/mm, 22-28 mm out) and a hard front-to-side break 33-42 mm out (32 -> 58 degrees
# in 12 mm); our skull build was masked off here, so nothing held it. In a young face the modiolus (a firm fibromuscular
# knot about 10 mm lateral to the commissure, up to 10 mm deep, reaching about 20 mm above, below and outward;
# Radiopaedia, 'Modiolus (mouth)') and the buccal fat pad's front lobe in front of the masseter (contributes significantly
# to facial contour and keeps its mass with age: PMC6952128) fill this region into one convex surface; a groove below the
# commissure (the labiomandibular fold, marionette line) comes with age. The region is the modiolus's reach round its
# centre (cheilion + 10 mm out), between the lips and the masseter's front, and it is solved as a tri-Laplacian
# (C2, Botsch and Sorkine 2008) fill with its border held, like the eye surround. Stages cached by their inputs.
#   python3 ref_perioral_fill.py COMPOSED.npz OUT.npz [CH_X CH_Y]
import numpy as np, sys, os, hashlib, json, time, trimesh, scipy.sparse as sp, scipy.sparse.linalg as spl
IN, OUT = sys.argv[1:3]
CH = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (24.2, 50.0)      # cheilion (ch-ch 48.5, Ferrario/Sforza women; height from our stomion)
P = dict(MOD_OUT=10.0, REACH=(13.0, 22.0), LIP=(26.0, 8.0), K=3, ZMIN=40.0)      # (REACH x, y semi-axes: the modiolus's ~20 mm reach upward and downward, 13 outward to stop at the masseter's front, 47 mm out. LIP: the lips and the commissure kept as the creator and the lip change set them. EXPERIMENTAL extents)
CACHE = os.environ.get('PERIORAL_CACHE', '/mnt/project-files/face-sculpt-study/cache/perioral'); os.makedirs(CACHE, exist_ok=True)
CODE = hashlib.sha1(open(__file__, 'rb').read()).hexdigest()[:10]
def fhash(*a): h = hashlib.sha1(); [h.update((open(x, 'rb').read() if isinstance(x, str) and os.path.exists(x) else json.dumps(x, sort_keys=True).encode())) for x in a]; return h.hexdigest()[:16]
def region(V):
    x = np.abs(V[:, 0]); y = V[:, 1]; cx = CH[0] + P['MOD_OUT']
    r = np.hypot((x - cx) / P['REACH'][0], (y - CH[1]) / P['REACH'][1]) < 1
    lip = np.hypot(x / P['LIP'][0], (y - CH[1]) / P['LIP'][1]) < 1
    return r & ~lip & (V[:, 2] > P['ZMIN'])
if __name__ == '__main__':
    t0 = time.time(); d = dict(np.load(IN)); V, F = d['V'].astype(float), d['F']
    key = fhash(IN, P, list(CH), CODE); f = os.path.join(CACHE, 'fill_' + key + '.npz')
    if os.path.exists(f): V2 = np.load(f)['V']; st = 'cached'
    else:
        # solved as a front height field on a regular 0.25 mm grid over the right half and mirrored: on the mesh itself the
        # cotangent tri-Laplacian gave the two sides different answers (left moved 1.95 mm, right 0.73) because the
        # creator's triangles run their diagonals the other way on the left, and a sixth-order operator magnifies that
        from scipy.interpolate import griddata
        from scipy.ndimage import map_coordinates
        N = trimesh.Trimesh(V, F, process=False).vertex_normals
        res = 0.25; xs = np.arange(0, 52 + 1e-6, res); ys = np.arange(20, 82 + 1e-6, res); GX, GY = np.meshgrid(xs, ys)
        Q = V.copy(); Q[:, 0] = np.abs(Q[:, 0]); sel = (Q[:, 2] > 20) & (N[:, 2] * np.sign(V[:, 0] + 1e-9) * 0 + N[:, 2] > 0.05) & (Q[:, 1] > 15) & (Q[:, 1] < 87) & (V[:, 0] >= 0)
        Z = griddata(Q[sel, :2], Q[sel, 2], (GX, GY), method='linear')
        G = np.c_[GX.ravel(), GY.ravel(), np.nan_to_num(Z.ravel(), nan=0)]
        fr = region(G) & np.isfinite(Z.ravel())
        h, w = GX.shape; n = h * w; idx = np.arange(n).reshape(h, w)
        I = []; J = []; W = []
        for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            a = idx[max(0, -di):h - max(0, di), max(0, -dj):w - max(0, dj)].ravel(); b = idx[max(0, di):h - max(0, -di) if h - max(0, -di) > 0 else h, max(0, dj):w - max(0, -dj)].ravel()
            I.append(a); J.append(b); W.append(np.ones(len(a)))
        I = np.concatenate(I); J = np.concatenate(J); W = np.concatenate(W)
        L = sp.csr_matrix((W, (I, J)), shape=(n, n)); L = L - sp.diags(np.asarray(L.sum(1)).ravel())
        A = L
        for _ in range(P['K'] - 1): A = L @ A
        A = A.tocsr(); z = np.nan_to_num(Z.ravel(), nan=0.0); fi = np.nonzero(fr)[0]; fx = np.nonzero(~fr)[0]
        zs = z.copy(); zs[fi] = spl.spsolve(A[fi][:, fi].tocsc(), -A[fi][:, fx] @ z[fx])
        dz = (zs - z).reshape(h, w)
        # back onto the mesh (both sides), along z, only on the front-facing skin inside the region's reach
        vr = region(V) & (N[:, 2] > 0.05)
        ci = (Q[:, 1] - ys[0]) / res; cj = (Q[:, 0] - xs[0]) / res
        V2 = V.copy(); V2[vr, 2] += map_coordinates(dz, [ci[vr], cj[vr]], order=1)
        np.savez_compressed(f, V=V2, dz=dz); st = round(time.time() - t0, 1)
    dv = V2 - V; d['V'] = V2; np.savez_compressed(OUT, **d)
    print(json.dumps(dict(stage=st, free=int(region(V).sum()), moved_max=float(np.linalg.norm(dv, axis=1).max()), out_mean=float(dv[region(V), 2].mean()), params=P, ch=CH)))
