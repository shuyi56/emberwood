# The creator's eye surround solved as one surface, on the baseline head (John 2026-12-11: "you need better connection
# between the face"). The method and its numbers are ref_periorbital_fuse.py's stage 2, unchanged: the surround from D0
# mm outside the lid opening (front view) out to an edge by direction (DOWN 24, the cheek's high point: lower lid margin
# to lid-cheek junction 10.4 mm, Fezza and Massry, the cheek fat lapping the rim, Collar et al.; OUT 19, past the lateral
# orbital rim; UP 18, the brow; IN 17, the nasal side wall stays the head's) is replaced by the tri-Laplacian fill of
# the positions (cotangent weights, lumped areas, K = 3; Botsch and Sorkine 2008: C2 at its boundary). The creator's lid
# builder lays its patch (26 skin rings of 240 spokes, round at the lids, a rectangle at its border) into a rectangular
# hole in the head's grid and ties its border ring to the hole's loop with triangles, so the mesh is already one piece
# and stage 1 (cut and stitch) is only a weld by position. The socket's lining and its back wall (grid points inside
# the hole, pushed back) are held. The fill's edge is the sculpt's by direction, or MARGIN mm past the patch's border
# where that lies further out (EXPERIMENTAL: the sculpt's patch was round and ended inside its edge; here the fill has
# to span the patch's rectangular border and its four corner diagonals to remove them).
# Before the fill, the lids take the Reference eye's shape (John 2026-12-11: "the folds under the eye ... we fixed already
# for the reference eye, import over those fixes"; "everything must follow from making the eyes look right"). Cuts
# showed the creator's own lid profile differs from the built Reference eye: a bead along the lid edge, a second bump
# 7 mm under it, and a hollow of 2.5 to 5 mm above the crease. The Reference eye's skin (reference_eye_joined.npz,
# built on a 14.04 mm ball) is scaled to this ball and read as a depth field; each lid point inside D0 takes the
# Reference's depth at the matching place (lash line to lash line by a thin-plate map, depth carried relative to the
# ball near the lid edge). D0 is the sculpt's 11 mm band at this ball's scale (11 x 12.0 / 14.04 = 9.4 mm). The fill
# then joins that band to the face.
#   python3 creator_surround_solve.py BASE.json OUT_TABLE.json OUT_DEBUG.npz
# BASE.json: tools dump of the page with window.__BL_DUMP (n, base, lash, f). Cached by hash of inputs, params and code.
import numpy as np, sys, os, hashlib, json, time, base64, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.ndimage import distance_transform_edt, map_coordinates
from matplotlib import path as mpath
from scipy.spatial import cKDTree
from scipy import ndimage
from scipy.interpolate import RBFInterpolator
from skimage import measure
BASE, OUT, DBG = sys.argv[1:4]
REF = os.environ.get('SURROUND_REF', '/mnt/project-files/face-sculpt-study/eye-build/reference_eye_joined.npz')
P = dict(D0=9.4, D0A=11.0, BALL0=1.5, BALL1=6.0, CORNER0=0.03, CORNER1=0.2, MED0=0.0, MED1=0.16, SOFT0=1.5, SOFT1=3.0, EDGE_MIN=0.45, FAIR=0.0, NS=300, RELAY0=1, RELAY1=21, RELAY_N=200, DOWN=24.0, OUT=19.0, UP=18.0, IN=17.0, K=3, MARGIN=4.0, NB=240, NSKIN=26, DQ=0.002)
P.update(json.loads(os.environ.get('SURROUND_P', '{}')))
CACHE = os.environ.get('SURROUND_CACHE', '/mnt/project-files/face-sculpt-study/cache/creator_surround/'); os.makedirs(CACHE, exist_ok=True)
def fhash(*parts):
    h = hashlib.sha1()
    for p in parts: h.update(open(p, 'rb').read() if isinstance(p, str) and os.path.isfile(p) else json.dumps(p, sort_keys=True).encode())
    return h.hexdigest()[:16]
RS=0.1; LIM=40
def raster(V,F,keep,ns=8):
    W=int(2*LIM/RS); Z=np.full((W,W),-1e9); T=V[F[keep]]
    for i in range(ns+1):
        for j in range(ns+1-i):
            u,v=i/ns,j/ns; p=T[:,0]*(1-u-v)+T[:,1]*u+T[:,2]*v
            ix=np.floor((p[:,0]+LIM)/RS).astype(int); iy=np.floor((p[:,1]+LIM)/RS).astype(int); m=(ix>=0)&(ix<W)&(iy>=0)&(iy<W)
            np.maximum.at(Z,(iy[m],ix[m]),p[m,2])
    return Z
def samp(Z,p): return ndimage.map_coordinates(Z,[(p[:,1]+LIM)/RS-0.5,(p[:,0]+LIM)/RS-0.5],order=1,mode='nearest')
def resample(L,n):
    Lc=np.r_[L,L[:1]]; s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Lc,axis=0),axis=1))]; t=np.linspace(0,s[-1],n,endpoint=False)
    return np.c_[np.interp(t,s,Lc[:,0]),np.interp(t,s,Lc[:,1])]
def csmooth(a,sg): return ndimage.gaussian_filter1d(a,sg,axis=0,mode='wrap')
def arcs(L):      # loop -> (upper, lower) arcs from the medial corner (min x) to the lateral (max x), each with its 0..1 parameter
    i0=L[:,0].argmin(); L=np.roll(L,-i0,axis=0); i1=L[:,0].argmax(); A=L[:i1+1]; B=np.r_[L[i1:],L[:1]][::-1]
    if A[:,1].mean()<B[:,1].mean(): A,B=B,A
    def par(P): s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; return s/s[-1]
    return (A,par(A)),(B,par(B))
def at(arc,t): P,s=arc; return np.c_[np.interp(t,s,P[:,0]),np.interp(t,s,P[:,1])]
def reference(path,k):      # (the Reference eye's skin, scaled by k about its ball's centre)
    R=np.load(path); V=(R['skinV'].astype(float)-R['centre'])*k; F=R['skinF']
    n=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); n/=np.maximum(np.linalg.norm(n,axis=1),1e-12)[:,None]
    if np.median(n[:,2])<0: n=-n
    Zv=raster(V,F,n[:,2]>0.35); cov=ndimage.binary_closing(Zv>-1e8,iterations=2); lab,_=ndimage.label(~cov); W=lab.shape[0]; hole=lab==lab[W//2,W//2]
    cc=max(measure.find_contours(hole.astype(float),0.5),key=len); H=np.c_[-LIM+(cc[:,1]+.5)*RS,-LIM+(cc[:,0]+.5)*RS]
    H=csmooth(resample(H,600),4); H=resample(H,600)
    Z=raster(V,F,n[:,2]>0.05); ok=Z>-1e8; idx=ndimage.distance_transform_edt(~ok,return_distances=False,return_indices=True); Zf=Z[tuple(idx)]
    # inside the opening the buffer holds nothing useful: fill from the rim
    Zs=ndimage.gaussian_filter(np.where(hole,np.nan,Zf),0) ; Zs=np.where(hole,Zf,Zf)
    tg=np.roll(H,-1,axis=0)-np.roll(H,1,axis=0); nr=np.c_[tg[:,1],-tg[:,0]]; nr/=np.linalg.norm(nr,axis=1)[:,None]
    if ((H-H.mean(0))*nr).sum(1).mean()<0: nr=-nr
    ts=np.arange(0,3.6,0.1); prof=np.stack([samp(ndimage.gaussian_filter(Zf,1.0),H+nr*t) for t in ts],1)
    tl=np.zeros(len(H))
    for i in range(len(H)):
        p=prof[i]; j=[q for q in range(1,len(ts)-1) if p[q]>=p[q-1] and p[q]>p[q+1] and p[q]-p[0]>0.15]
        tl[i]=ts[j[0]] if j else 0.0
    tl=csmooth(ndimage.median_filter(tl,25,mode='wrap'),10); lip=H+nr*tl[:,None]
    lip=resample(lip,600)
    # the depth buffer is stepped at its 0.1 mm cell: on the builder's thin triangles (spokes 0.1 mm apart) a 0.05 mm step is
    # a 30 degree kink, so the field is smoothed (0.4 mm), using only skin outside the lash line so the lid's edge is not pulled in
    W=Zf.shape[0]; gx,gy=np.meshgrid(-LIM+(np.arange(W)+.5)*RS,-LIM+(np.arange(W)+.5)*RS); from matplotlib import path as mp_
    out=(~mp_.Path(lip).contains_points(np.c_[gx.ravel(),gy.ravel()]).reshape(W,W)).astype(float)
    Z2=ndimage.gaussian_filter(Zf*out,12.0)/np.maximum(ndimage.gaussian_filter(out,12.0),1e-6)
    Zf=ndimage.gaussian_filter(Zf*out,4.0)/np.maximum(ndimage.gaussian_filter(out,4.0),1e-6)
    return dict(k=k,Z=Zf,Z2=Z2,cover=ok,hole=H,lip=lip,tl=tl,r=float(R['radius'])*k)
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
t_all = time.time(); rep = dict(stages={})
# ---- stage 1: weld ----
k1 = fhash(BASE, 'weld4'); f1 = os.path.join(CACHE, 'weld_' + k1 + '.npz'); t = time.time()
if os.path.exists(f1):
    d = np.load(f1); V0, F0, inv, lash, HH = d['V0'], d['F0'], d['inv'], d['lash'], float(d['HH']); BALL = d['BALL']; rep['stages']['weld'] = 'cached'
else:
    J = json.load(open(BASE)); n = J['n']; HH = J['HH']; V0 = np.array(J['base'], float).reshape(-1, 3) * 219 / HH
    F0 = np.array(J['f']).reshape(-1, 3); F0 = F0[(F0 < n).all(1)]
    lash = np.array([L['idx'] for L in sorted(J['lash'], key=lambda L: -L['side'])])      # (+1 first)
    key = np.round(V0 / 0.01).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
    S_ = J['S']; BALL = np.array([S_['cx'], S_['cz'], -S_['cy'], S_['r']]) * 219 / HH      # (the ball: centre x, y, z and radius, side +1)
    np.savez_compressed(f1, V0=V0, F0=F0, inv=inv, lash=lash, HH=HH, BALL=BALL); rep['stages']['weld'] = round(time.time() - t, 1)
n0 = len(V0); nw = inv.max() + 1; V = np.zeros((nw, 3)); V[inv] = V0; F = inv[F0]; nG = int(lash.min()) - (P['NSKIN'] - 1) * P['NB']
F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
# ---- stage 1a: the head's facets faired ----
# (John 2026-12-11, "dark triangles at the cheeks".) The surface directions of the bare head show flat facets with straight
# creases of 1 to 3 degrees between them: fans from the lid patch's corners across the cheeks and temples, a wedge between
# the brows. They are in the imported head itself (present with every shape key at the baseline's value; her own shape
# change is smooth, kinks under 0.04 mm): the head table was laid by linear interpolation over a triangulation of the
# skull sections (build_table.py, griddata method 'linear'), which is flat inside each triangle. The inputs of that build
# are gone, so the grid itself is faired here: each grid point moves toward the Gaussian mean of its neighbours over
# FAIR mm (EXPERIMENTAL: 3 mm, the least that took the creases out of the direction map), except at the nose, the mouth,
# the ears and the neck, and never mixing with the sockets' back walls.
# OFF by default (FAIR 0). Tried at 3 mm: points moved up to 1.0 mm (median 0.06), edges turning over 2 degrees on the
# cheek fell 1553 to 1346 and on the forehead 286 to 192, and nothing changed to the eye in the render. The lines John saw
# were not these: they were the lid patch's share of the face's shape change (apply-baseline-lids.py, step 4) and the
# nose's cast shadow. Kept for a head that needs it.
kf = fhash(f1, {k: P[k] for k in ('FAIR', 'NS', 'NB', 'NSKIN')}, 'fair3'); ff = os.path.join(CACHE, 'fair_' + kf + '.npz'); t = time.time()
if P['FAIR'] <= 0: ff = f1; rep['stages']['fair'] = 'off'
elif os.path.exists(ff): d = np.load(ff); V = d['V']; rep['fair'] = json.loads(str(d['rep'])); rep['stages']['fair'] = 'cached'
else:
    NS_ = P['NS']; NR_ = nG // NS_; gi = inv[:nG]; G = V[gi].reshape(NR_, NS_, 3); used = np.zeros(nw, bool); used[F.ravel()] = True; ok = used[gi].reshape(NR_, NS_)
    for si, s_ in enumerate((1, -1)):
        li = lash[si]; base = li[0] - (P['NSKIN'] - 1) * P['NB']; r0 = V0[base: base + P['NB']][:, :2]
        ok &= ~(mpath.Path(r0).contains_points(G.reshape(-1, 3)[:, :2]).reshape(NR_, NS_) & (G[:, :, 2] > 0))
    x, y, z = G[:, :, 0], G[:, :, 1], G[:, :, 2]; fr_ = ok & (z > 30)
    dr = np.median(np.linalg.norm(G[1:] - G[:-1], axis=2)[fr_[1:] & fr_[:-1]]); dc = np.median(np.linalg.norm(G - np.roll(G, 1, axis=1), axis=2)[fr_ & np.roll(fr_, 1, axis=1)])
    sg = (P['FAIR'] / dr, P['FAIR'] / dc); okf = ok.astype(float)
    # (the grid is the head's own: a row is a height, a column an angle round the axis. Only each point's distance from the
    # axis is smoothed, so no point slides along the surface; within two widths of a socket the mean is one-sided and is not used)
    rad = np.hypot(x, z); den = ndimage.gaussian_filter(okf, sg, mode=('nearest', 'wrap')); rs_ = ndimage.gaussian_filter(rad * okf, sg, mode=('nearest', 'wrap')) / np.maximum(den, 1e-6)
    Gs = G.copy(); Gs[:, :, 0] = x * rs_ / np.maximum(rad, 1e-6); Gs[:, :, 2] = z * rs_ / np.maximum(rad, 1e-6)
    box = lambda x0, x1, y0, y1, e: ss(x0 - e, x0, x) * ss(x1 + e, x1, x) * ss(y0 - e, y0, y) * ss(y1 + e, y1, y)
    feat = np.maximum(box(-17, 17, 60, 100, 5), box(-28, 28, 34, 58, 5))      # (the nose with its wings; the lips)
    w = okf * ss(0.9, 0.995, den) * (1 - feat) * ss(15, 35, z) * ss(12, 28, y) * ss(175, 160, y)      # (not the crown: there the distance from the axis falls too fast for this mean)
    Gn = G + (Gs - G) * w[:, :, None]; mvf = np.linalg.norm(Gn - G, axis=2)
    V = V.copy(); V[gi] = Gn.reshape(-1, 3)
    rep['fair'] = dict(row_mm=float(dr), col_mm=float(dc), moved_max=float(mvf.max()), moved_p95=float(np.percentile(mvf[w > 0.5], 95)), moved_p50=float(np.median(mvf[w > 0.5])), points=int((w > 0.01).sum()))
    np.savez_compressed(ff, V=V, rep=json.dumps(rep['fair'])); rep['stages']['fair'] = round(time.time() - t, 1)
Vraw = np.zeros((nw, 3)); Vraw[inv] = V0
def solve(V, d0, X):      # the tri-Laplacian fill of the field X (positions, or a displacement) over the surround of the mesh V from d0 outward
    used = np.zeros(nw, bool); used[F.ravel()] = True
    lining = np.zeros(n0, bool); free = np.zeros(nw, bool); info = {}
    for si, s in enumerate((1, -1)):
        li = lash[si]; base = li[0] - (P['NSKIN'] - 1) * P['NB']; lining[li[-1] + 1: base + 9840] = True
        o = V0[li].mean(0); Q = (V - o * [1, 1, 1]) * [s, 1, 1]; Q[:, 0] = (V[:, 0] * s - o[0] * s)
        L = (V0[li] - o)[:, :2] * [s, 1]; cen = L.mean(0)
        x0, x1, y0, y1, rs = -60, 60, -60, 50, 0.2; W = int((x1 - x0) / rs); H = int((y1 - y0) / rs)
        gx, gy = np.meshgrid(x0 + (np.arange(W) + 0.5) * rs, y1 - (np.arange(H) + 0.5) * rs)
        D = distance_transform_edt(~mpath.Path(L).contains_points(np.c_[gx.ravel(), gy.ravel()]).reshape(H, W)) * rs
        dq = map_coordinates(D, [(y1 - Q[:, 1]) / rs - 0.5, (Q[:, 0] - x0) / rs - 0.5], order=1, mode='nearest')
        th = np.arctan2(Q[:, 1] - cen[1], Q[:, 0] - cen[0]); c, sn = np.cos(th), np.sin(th)
        w_dn = ss(0.0, 0.6, -sn); w_up = ss(0.0, 0.6, sn); w_out = ss(0.0, 0.7, c) * (1 - w_dn) * (1 - w_up); w_in = ss(0.0, 0.7, -c) * (1 - w_dn) * (1 - w_up)
        b = (P['DOWN'] * w_dn + P['UP'] * w_up + P['OUT'] * w_out + P['IN'] * w_in) / (w_dn + w_up + w_out + w_in + 1e-9)
        do = np.where((sn < 0) & (c < 0), P['IN'] + (b - P['IN']) * ss(-0.75, -0.25, c), b)
        # the builder's border (ring 0) by direction: the fill's edge is at least MARGIN past it
        r0 = V0[base: base + P['NB']]; tr = cKDTree((r0 - o)[:, :2] * [s, 1]); db = tr.query(Q[:, :2])[0]
        inside = mpath.Path((r0 - o)[:, :2] * [s, 1]).contains_points(Q[:, :2])
        front = (Q[:, 2] > -40) & (np.abs(Q[:, 0]) < 45) & (np.abs(Q[:, 1]) < 45) & (V[:, 0] * s > 1.0)
        info[s] = dict(border_min=float(dq[inv[base: base + P['NB']]].min()), border_max=float(dq[inv[base: base + P['NB']]].max()))
        gin = np.zeros(nw, bool); gin[inv[:nG]] = True; back = gin & inside      # (the socket's back wall: grid points inside the hole)
        free |= front & ~back & (dq > d0) & ((dq < do) | inside | (db < P['MARGIN']))
    lw = np.zeros(nw, bool); lw[inv[lining]] = True; free &= used & ~lw
    def cot(a, b, c):
        u = V[a] - V[c]; w = V[b] - V[c]; return np.einsum('ij,ij->i', u, w) / np.maximum(np.linalg.norm(np.cross(u, w), axis=1), 1e-9)
    i, j, k = F[:, 0], F[:, 1], F[:, 2]
    ck, ci, cj = cot(i, j, k), cot(j, k, i), cot(k, i, j)
    I = np.r_[i, j, j, k, k, i]; Jx = np.r_[j, i, k, j, i, k]; Wt = 0.5 * np.clip(np.r_[ck, ck, ci, ci, cj, cj], 1e-3, 1e3)
    C = sp.csr_matrix((Wt, (I, Jx)), shape=(nw, nw)); C = C - sp.diags(np.asarray(C.sum(1)).ravel())
    fa = 0.5 * np.linalg.norm(np.cross(V[j] - V[i], V[k] - V[i]), axis=1)
    area = np.zeros(nw); np.add.at(area, F.ravel(), np.repeat(fa / 3, 3)); Mi = sp.diags(1 / np.maximum(area, 1e-6))
    Lp = Mi @ C; A = Lp
    for _ in range(P['K'] - 1): A = Lp @ A
    A = A.tocsr(); fr = np.nonzero(free)[0]; fx = np.nonzero(~free)[0]
    Aff = A[fr][:, fr].tocsc(); rhs = -A[fr][:, fx] @ X[fx]
    lu = spl.splu(Aff); X2 = X.copy(); X2[fr] = np.column_stack([lu.solve(rhs[:, c]) for c in range(3)]); return X2, free, info
CODE = fhash(__file__)
# ---- stage 2: the join faired (the sculpt's fill of the positions, from its own 11 mm) ----
k2 = fhash(ff, {k: P[k] for k in ('D0A', 'DOWN', 'OUT', 'UP', 'IN', 'K', 'MARGIN', 'NB', 'NSKIN')}, CODE); f2 = os.path.join(CACHE, 'fill_' + k2 + '.npz'); t = time.time()
if os.path.exists(f2): d = np.load(f2); V2 = d['V2']; freeA = d['free']; rep['stages']['fill'] = 'cached'
else:
    V2, freeA, info = solve(V, P['D0A'], V); rep['info'] = info; np.savez_compressed(f2, V2=V2, free=freeA); rep['stages']['fill'] = round(time.time() - t, 1)
# ---- stage 3: each point put on the solved surface at its nearest place ----
# The fill also slides points along the surface (up to 8 mm at the patch's corners). The page's uvs and paint are tied to
# each point's place, so only the surface is taken: every free point moves to the closest point of the solved surface.
k3 = fhash(f2, 'proj4'); f3 = os.path.join(CACHE, 'proj_' + k3 + '.npz'); t = time.time()
if os.path.exists(f3): VA = np.load(f3)['VA']; rep['stages']['project'] = 'cached'
else:
    def closest(p, a, b, c):      # closest point on triangles (Ericson, Real-Time Collision Detection 5.1.5), rowwise
        ab = b - a; ac = c - a; ap = p - a; d1 = (ab * ap).sum(1); d2 = (ac * ap).sum(1)
        bp = p - b; d3 = (ab * bp).sum(1); d4 = (ac * bp).sum(1); cp_ = p - c; d5 = (ab * cp_).sum(1); d6 = (ac * cp_).sum(1)
        va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
        den = np.maximum(va + vb + vc, 1e-30); v = vb / den; w = vc / den; out = a + ab * v[:, None] + ac * w[:, None]
        def put(m, val): out[m] = val[m]
        m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0); wq = (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-30); put(m, b + (c - b) * wq[:, None])
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0); wq = d2 / np.maximum(d2 - d6, 1e-30); put(m, a + ac * wq[:, None])
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0); wq = d1 / np.maximum(d1 - d3, 1e-30); put(m, a + ab * wq[:, None])
        put((d6 >= 0) & (d5 <= d6), c); put((d3 >= 0) & (d4 <= d3), b); put((d1 <= 0) & (d2 <= 0), a); return out
    fr = np.nonzero(freeA)[0]; Ff = F[freeA[F].any(1)]; KN = 24
    _, nn = cKDTree(V2[Ff].mean(1)).query(V[fr], k=KN); best = np.full(len(fr), 1e18); V3 = V.copy(); bp_ = V[fr].copy()
    for q in range(KN):
        T = Ff[nn[:, q]]; cq = closest(V[fr], V2[T[:, 0]], V2[T[:, 1]], V2[T[:, 2]]); dq_ = ((cq - V[fr]) ** 2).sum(1)
        m = dq_ < best; best[m] = dq_[m]; bp_[m] = cq[m]
    VA = V3; VA[fr] = bp_; np.savez_compressed(f3, VA=VA); rep['stages']['project'] = round(time.time() - t, 1)
Vbase = V; V = VA
# ---- stage 4: the Reference eye's lids ----
# (MED0/MED1: the ramp in from the MEDIAL corner only, 0 to 0.16 of the eye's width, 4 mm (0.06 left a crease line down from the corner), against the lateral corner's 3.8 mm. John 2026-12-11,
# caruncle: the lids must lie over the caruncle, so the inner corner takes the Reference's depth too; the corner pits that rejection 627 found
# were at the lateral side.)
kl = fhash(f3, REF, {k: P[k] for k in ('D0', 'BALL0', 'BALL1', 'CORNER0', 'CORNER1', 'MED0', 'MED1', 'SOFT0', 'SOFT1', 'EDGE_MIN', 'NB', 'NSKIN')}, 'lids12'); fl = os.path.join(CACHE, 'lids_' + kl + '.npz'); t = time.time()
if os.path.exists(fl): d = np.load(fl); VL = d['VL']; rep['lids'] = json.loads(str(d['rep'])); rep['stages']['lids'] = 'cached'
else:
    # The Reference eye was built round a 14.04 mm ball with a 23 mm opening; this head has a 12 mm ball (life) and a wider
    # opening. The lids are matched by the opening, not the ball: the Reference is scaled so its lash line is as wide as
    # this baseline's, and depth is carried as height over each eye's own ball near the lid edge and from each ball's
    # front pole further out.
    Lw0 = (V0[lash[0]] - BALL[:3])[:, :2]; R1 = reference(REF, 1.0); kref = np.ptp(Lw0[:, 0]) / np.ptp(R1['lip'][:, 0]); Rf = reference(REF, kref); VL = V.copy(); rl = {'k': float(kref), 'ref_ball_r': Rf['r']}
    for si, s in enumerate((1, -1)):
        C = BALL[:3] * [s, 1, 1]; li = lash[si]; base = li[0] - (P['NSKIN'] - 1) * P['NB']; ix = np.unique(inv[base: base + P['NSKIN'] * P['NB']])
        Q = (V[ix] - C) * [s, 1, 1]; Lw = (V0[li] - C)[:, :2] * [s, 1]
        aw, bw = arcs(Lw); ar, br = arcs(Rf['lip']); tt = np.linspace(0, 1, 40); an = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        src = np.r_[at(aw, tt), at(bw, tt[1:-1]), 40 * np.c_[np.cos(an), np.sin(an)]]; dst = np.r_[at(ar, tt), at(br, tt[1:-1]), 40 * np.c_[np.cos(an), np.sin(an)]]
        tps = RBFInterpolator(src, dst, kernel='thin_plate_spline', smoothing=1e-3); pr = tps(Q[:, :2])
        Lz = (V[inv[li]] - C)[:, 2]; L3 = resample(np.c_[Lw, Lz][:, [0, 1]], 2400); sA = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[Lw, Lw[:1]], axis=0), axis=1))]; Ldz = np.interp(np.linspace(0, sA[-1], 2400, endpoint=False), sA, np.r_[Lz, Lz[:1]])
        Ld = L3; dd, jn = cKDTree(Ld).query(Q[:, :2]); tx = (Q[:, 0] - Lw[:, 0].min()) / np.ptp(Lw[:, 0]); wc = ss(P['MED0'], P['MED1'], tx) * ss(1 - P['CORNER0'], 1 - P['CORNER1'], tx)      # (by the point's own place across the eye, a 3.8 mm ramp in from each corner: the corners stay the builder's, the Reference's corner pits lie elsewhere; a ramp by the nearest lash point turned in under 1 mm and left a ridge)
        outside = ~mpath.Path(Lw).contains_points(Q[:, :2]); dd = np.where(outside, dd, 0.0)
        # depth is carried relative to the lash line: this head's lid builder seats the lash line on this head's ball (the
        # Reference's ball is 14.04 mm against 12, so depths over the ball or from its front pole do not carry: at the
        # corners they differed by 5 to 8 mm). Each point takes the Reference's depth below or above its own lash line at
        # the matching place, added to this head's lash line there.
        prl = tps(Ld[jn])
        wl = ss(P['SOFT0'], P['SOFT1'], dd) * ss(0.0, -1.5, Q[:, 1] - np.interp(Q[:, 0], bw[0][:, 0], bw[0][:, 1]))
        zn = Ldz[jn] + samp(Rf['Z'], pr) * (1 - wl) + samp(Rf['Z2'], pr) * wl - samp(Rf['Z'], prl)
        m = (dd <= P['D0']) & (samp(Rf['cover'].astype(float), pr) > 0.5); dz = zn - Q[:, 2]
        VL[ix[m], 2] += (dz * wc)[m]
        # the lid's edge behind the lash line (the builder's rings 26 to 31, from the lash line to where the lid meets the
        # ball) follows the lash line's change in proportion to its height off the ball, so the edge keeps one flat top
        lk = inv[li]; dzl = VL[lk, 2] - V[lk, 2]; rho = lambda a: np.linalg.norm(V[a] - C, axis=1); r25 = rho(lk); r31 = rho(inv[base + (P['NSKIN'] + 5) * P['NB'] + np.arange(P['NB'])])
        for rg in range(P['NSKIN'], P['NSKIN'] + 6):
            a_ = inv[base + rg * P['NB'] + np.arange(P['NB'])]; VL[a_, 2] = V[a_, 2] + dzl * np.clip((rho(a_) - r31) / np.maximum(r25 - r31, 1e-6), 0, 1)
        # and the edge keeps its slope: lowered alone, the lash line left the edge's top facing the camera as a wide band (the
        # Reference's edge top faces up, 0.5 mm deep in front view). The top's width shrinks with its height, toward the ball.
        i31 = inv[base + (P['NSKIN'] + 5) * P['NB'] + np.arange(P['NB'])]; fz = np.clip((VL[lk, 2] - V[i31, 2]) / np.maximum(V[lk, 2] - V[i31, 2], 1e-6), P['EDGE_MIN'], 1.0)
        for rg in range(P['NSKIN'] - 1, P['NSKIN'] + 5):
            a_ = inv[base + rg * P['NB'] + np.arange(P['NB'])]; VL[a_, :2] = V[i31, :2] + (V[a_, :2] - V[i31, :2]) * fz[:, None]
        lr = np.isin(ix, inv[li])
        rl[s] = dict(points=int(m.sum()), uncovered=int(((dd <= P['D0']) & ~m).sum()), map_shift_max=float(np.linalg.norm(pr - Q[:, :2], axis=1)[m].max()),
                     lash_ring_dz=[float(x) for x in np.percentile(dz[lr], [0, 50, 100])], dz=[float(x) for x in np.percentile(dz[m], [0, 5, 50, 95, 100])])
    rep['lids'] = rl; np.savez_compressed(fl, VL=VL, rep=json.dumps(rl)); rep['stages']['lids'] = round(time.time() - t, 1)
# ---- stage 5: the lids' change carried out into the face ----
# The lids' change (a displacement, straight forward or back) is known inside D0 and is nothing outside the surround. In
# between it is the tri-Laplacian fill of the displacement (Botsch and Sorkine 2008, the same operator), so the change
# fades into the brow, temple, nose wall and cheek with continuous curvature and no point slides along the surface.
k5 = fhash(fl, {k: P[k] for k in ('D0', 'DOWN', 'OUT', 'UP', 'IN', 'K', 'MARGIN')}, CODE); f5 = os.path.join(CACHE, 'blend_' + k5 + '.npz'); t = time.time()
if os.path.exists(f5): d = np.load(f5); V5 = d['V5']; free = d['free']; rep['stages']['blend'] = 'cached'
else:
    D5, free, _ = solve(V, P['D0'], VL - V); V5 = V + D5; np.savez_compressed(f5, V5=V5, free=free); rep['stages']['blend'] = round(time.time() - t, 1)
# ---- stage 6: the patch's rings re-laid evenly on the solved surface ----
# (John 2026-12-11, "what's the remaining cause of the deformations": the builder's rings are round at the lids and a
# rectangle at the border, and along the rectangle's diagonals its spokes crowd to 0.1 to 0.2 mm apart, against 0.6 to
# 0.7 mm elsewhere; a triangle that thin turns a 0.05 mm depth difference into a line.) The surface is kept and only the
# points' places on it change: rings RELAY0 to RELAY1 are relaxed as a lattice (each point toward the mean of its four
# neighbours along its ring and its spoke, the discrete harmonic map between the border and the lid), and put back on
# the solved surface at the nearest place. The page moves each point's uv with it.
k6 = fhash(f5, {k: P[k] for k in ('RELAY0', 'RELAY1', 'RELAY_N', 'NB', 'NSKIN')}, CODE); f6 = os.path.join(CACHE, 'relay_' + k6 + '.npz'); t = time.time()
def lattice(si): li = lash[si]; base = li[0] - (P['NSKIN'] - 1) * P['NB']; return inv[base + np.arange(P['NSKIN'] * P['NB'])].reshape(P['NSKIN'], P['NB'])
def spacing(X):
    out = {}
    for si in range(2):
        G = X[lattice(si)]; sp_ = np.linalg.norm(G - np.roll(G, 1, axis=1), axis=2)[1:22]; rg = np.linalg.norm(G[1:] - G[:-1], axis=2)[:21]
        out[si] = dict(spoke_min=float(sp_.min()), spoke_p1=float(np.percentile(sp_, 1)), spoke_med=float(np.median(sp_)), ring_min=float(rg.min()), ring_med=float(np.median(rg)))
    return out
if os.path.exists(f6): V6 = np.load(f6)['V6']; rep['stages']['relay'] = 'cached'
else:
    def closest(p, a, b, c):
        ab = b - a; ac = c - a; ap = p - a; d1 = (ab * ap).sum(1); d2 = (ac * ap).sum(1)
        bp = p - b; d3 = (ab * bp).sum(1); d4 = (ac * bp).sum(1); cp_ = p - c; d5 = (ab * cp_).sum(1); d6 = (ac * cp_).sum(1)
        va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
        den = np.maximum(va + vb + vc, 1e-30); v = vb / den; w = vc / den; out = a + ab * v[:, None] + ac * w[:, None]
        def put(m, val): out[m] = val[m]
        m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0); wq = (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-30); put(m, b + (c - b) * wq[:, None])
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0); wq = d2 / np.maximum(d2 - d6, 1e-30); put(m, a + ac * wq[:, None])
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0); wq = d1 / np.maximum(d1 - d3, 1e-30); put(m, a + ab * wq[:, None])
        put((d6 >= 0) & (d5 <= d6), c); put((d3 >= 0) & (d4 <= d3), b); put((d1 <= 0) & (d2 <= 0), a); return out
    V6 = V5.copy()
    for si in range(2):
        Lt = lattice(si); G = V5[Lt].copy(); skinv = np.zeros(nw, bool); skinv[Lt.ravel()] = True; skinv[inv[:nG]] = True
        Fs_ = F[skinv[F].all(1)]; Fs_ = Fs_[np.linalg.norm(V5[Fs_].mean(1) - G.reshape(-1, 3).mean(0), axis=1) < 60]; tree = cKDTree(V5[Fs_].mean(1)); r0_, r1_ = P['RELAY0'], P['RELAY1']
        def project(Q_):
            _, nn = tree.query(Q_, k=32); best = np.full(len(Q_), 1e18); o_ = Q_.copy()
            for q in range(32):
                T = Fs_[nn[:, q]]; cq = closest(Q_, V5[T[:, 0]], V5[T[:, 1]], V5[T[:, 2]]); dq_ = ((cq - Q_) ** 2).sum(1); m = dq_ < best; best[m] = dq_[m]; o_[m] = cq[m]
            return o_
        for it in range(P['RELAY_N']):
            avg = (G[r0_ - 1:r1_] + G[r0_ + 1:r1_ + 2] + np.roll(G, 1, axis=1)[r0_:r1_ + 1] + np.roll(G, -1, axis=1)[r0_:r1_ + 1]) / 4
            G[r0_:r1_ + 1] += 0.5 * (avg - G[r0_:r1_ + 1])
            if it % 4 == 3 or it == P['RELAY_N'] - 1: G[r0_:r1_ + 1] = project(G[r0_:r1_ + 1].reshape(-1, 3)).reshape(r1_ - r0_ + 1, P['NB'], 3)
        V6[Lt[r0_:r1_ + 1]] = G[r0_:r1_ + 1]
    np.savez_compressed(f6, V6=V6); rep['stages']['relay'] = round(time.time() - t, 1)
rep['spacing_before'] = spacing(V5); rep['spacing_after'] = spacing(V6); rep['relay_move_max'] = float(np.linalg.norm(V6 - V5, axis=1).max()); V5s = V5; V5 = V6
# ---- stage 7: the surround as one depth field, and every point seated on it ----
# (John 2026-12-11: "diagnose all this crinkling and problems near the eyes", then "also rebuild the patch join", "make sure you
# read proper sculpting".) Measured: (1) stage 4 tied each point's depth to its NEAREST lash point; from 2 to 9 mm away that
# lookup is unstable (median 0.64 mm, up to 5.3 mm from the point's own spoke), so neighbouring spokes took depths 0.036 mm
# apart (the builder: 0.010) across a 0.4 mm gap, a tilt of 3 to 7 degrees, streaks the length of the band. (2) Stages 2 and 5
# solve the surface ON the patch's own triangles: 240 spokes round at the lids, a rectangle at the border, tied to the head's
# grid by a strip of uneven triangles; the layout prints into the shape (creases of 5 to 8 degrees along the rectangle's
# diagonals, a 13.5 degree turn at the tie). Sculpting practice (ZBrush orbital construction, novedge.com: "the socket should
# read as one continuous cavity, not a line cut around the eye", primary planes before detail, judged in a neutral material
# under several lights; face topology guides: even spacing, no sudden size change, poles only on flat areas) says the form
# comes first and the mesh follows it. So the form is now defined apart from the mesh, as a depth field over the front view
# (FRS mm cells) in each eye's own frame:
#   - inside the band (D0 from the lash line): the Reference's depth at the matching place plus an offset that makes it meet
#     this head's lash line. The offset is known on the lash line and is carried outward as a harmonic function (Laplace's
#     equation on the raster; Botsch and Sorkine 2008, a boundary displacement propagated by a Laplacian solve), not by the
#     nearest lash point. The corner ramps (MED, CORNER) blend to the builder's surface as before.
#   - from the band out to the fill's edge (the same edge as stage 2): the bi-harmonic fill of the depth between the band and
#     the untouched face (C1, tangent-continuous, at both; ibid.), solved on the raster, so no triangle shape enters it.
# Every skin point in the band or the fill then takes the field's depth at its own place (cubic sampling), keeping the places
# stages 3 and 6 gave it. Stages 2 to 6 now only decide where points sit; this stage decides the surface.
P.setdefault('FRS', 0.2); P.setdefault('LIVE', 0); P.setdefault('ZD', 0.0); P.setdefault('ZW', 22.0); P.setdefault('OFS', 5.0)
# EXPERIMENTAL, off by default (FRAME 0): the frame fit (John, Dec 11: 'fit the features to the eyes'). The eye is the Reference's, so the brow ridge, the nose root and the
# under-eye that frame it must come from the same face: sculpting sets brow, nose and cheek as 'a strong setting' the eye sits in.
# G is the large-form difference between the Reference's frame and this head's (Gaussian low-pass, FRAME_SIG mm: forms over about
# twice that carry across, skin detail does not), known FRAME_IN mm inside the Reference's coverage, zero FRAME_OUT mm outside it
# (the flat forehead, the cheek), bi-harmonic between; the raster ends on the midline, where its natural border mirrors the field.
P.setdefault('FRAME', 0.0); P.setdefault('FRAME_SIG', 3.0); P.setdefault('FRAME_IN', 4.0); P.setdefault('FRAME_OUT', 12.0)
k7 = fhash(f6, REF, {k: P[k] for k in ('D0', 'CORNER0', 'CORNER1', 'MED0', 'MED1', 'SOFT0', 'SOFT1', 'NB', 'NSKIN', 'FRS', 'FRAME', 'FRAME_SIG', 'FRAME_IN', 'FRAME_OUT', 'LIVE', 'ZW', 'OFS', 'ZD')}, 'field9'); f7 = os.path.join(CACHE, 'field_' + k7 + '.npz'); t = time.time()
if os.path.exists(f7): d = np.load(f7); V7 = d['V7']; rep['field'] = json.loads(str(d['rep'])); rep['stages']['field'] = 'cached'
else:
    Lw0 = (V0[lash[0]] - BALL[:3])[:, :2]; R1 = reference(REF, 1.0); kref = np.ptp(Lw0[:, 0]) / np.ptp(R1['lip'][:, 0]); Rf = reference(REF, kref)
    V7 = V5.copy(); rf = {}; rs = P['FRS']; X0, X1, Y0, Y1 = -float(abs(BALL[0])), 48.0, -42.0, 46.0; Wf = int(round((X1 - X0) / rs)); Hf = int(round((Y1 - Y0) / rs))
    gx, gy = np.meshgrid(X0 + (np.arange(Wf) + 0.5) * rs, Y0 + (np.arange(Hf) + 0.5) * rs); GP = np.c_[gx.ravel(), gy.ravel()]
    cell = lambda xy: [(xy[:, 1] - Y0) / rs - 0.5, (xy[:, 0] - X0) / rs - 0.5]
    used = np.zeros(nw, bool); used[F.ravel()] = True; sk = np.zeros(nw, bool); ring_of = np.full(nw, -1)
    gi = inv[:nG]; gsk = used[gi].copy()
    for si, s in enumerate((1, -1)):
        Lt = lattice(si); sk[Lt.ravel()] = True; ring_of[Lt.ravel()] = np.repeat(np.arange(P['NSKIN']), P['NB'])
        gsk &= ~(mpath.Path(Vbase[Lt[0]][:, :2]).contains_points(Vbase[gi][:, :2]) & (Vbase[gi][:, 2] > 0))      # (not the socket's back wall)
    sk[gi[gsk]] = True; Fs = F[sk[F].all(1)]
    def zbuf(Vq, Fq):      # depth at each cell's centre, exact on the triangles (the front-most)
        Z = np.full((Hf, Wf), -1e9); cen = Vq[Fq].mean(1); Fq = Fq[(cen[:, 0] > X0 - 2) & (cen[:, 0] < X1 + 2) & (cen[:, 1] > Y0 - 2) & (cen[:, 1] < Y1 + 2) & (cen[:, 2] > -30)]
        for tq in Fq:
            Pq = Vq[tq]; xs = (Pq[:, 0] - X0) / rs - 0.5; ys = (Pq[:, 1] - Y0) / rs - 0.5
            i0 = max(int(np.ceil(xs.min())), 0); i1 = min(int(np.floor(xs.max())), Wf - 1); j0 = max(int(np.ceil(ys.min())), 0); j1 = min(int(np.floor(ys.max())), Hf - 1)
            if i1 < i0 or j1 < j0: continue
            den = (xs[1] - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (ys[1] - ys[0])
            if abs(den) < 1e-12: continue
            qx, qy = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
            l1 = ((qx - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (qy - ys[0])) / den; l2 = ((xs[1] - xs[0]) * (qy - ys[0]) - (qx - xs[0]) * (ys[1] - ys[0])) / den; l0 = 1 - l1 - l2
            mk = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9); zz = l0 * Pq[0, 2] + l1 * Pq[1, 2] + l2 * Pq[2, 2]; sub = Z[j0:j1 + 1, i0:i1 + 1]; sub[mk] = np.maximum(sub[mk], zz[mk])
        return Z
    # the raster's Laplacian (5 points, natural at the raster's own border)
    idg = np.arange(Hf * Wf).reshape(Hf, Wf); ea = np.r_[idg[:, :-1].ravel(), idg[:-1, :].ravel()]; eb = np.r_[idg[:, 1:].ravel(), idg[1:, :].ravel()]
    Lr = sp.csr_matrix((np.ones(2 * len(ea)), (np.r_[ea, eb], np.r_[eb, ea])), shape=(Hf * Wf, Hf * Wf)); Lr = (Lr - sp.diags(np.asarray(Lr.sum(1)).ravel())).tocsr()
    A3 = (Lr @ Lr).tocsr()      # (the bi-harmonic operator: C1 at both edges. The tri-harmonic one, C2, is too ill-conditioned on 44,000 cells in double precision: it left a 45 mm pit)
    for si, s in enumerate((1, -1)):
        C = BALL[:3] * [s, 1, 1]; li = lash[si]; Lt = lattice(si); fl_ = lambda X_: (X_ - C) * [s, 1, 1]
        Qb = fl_(Vbase); Q5 = fl_(V5); Lw = (V0[li] - C)[:, :2] * [s, 1]; Lz = (V[inv[li]] - C)[:, 2]
        H0 = zbuf(Qb, Fs); ok0 = H0 > -1e8; H0f = H0[tuple(ndimage.distance_transform_edt(~ok0, return_distances=False, return_indices=True))]
        aw, bw = arcs(Lw); ar, br = arcs(Rf['lip']); tt = np.linspace(0, 1, 40); an = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        src = np.r_[at(aw, tt), at(bw, tt[1:-1]), 40 * np.c_[np.cos(an), np.sin(an)]]; dst = np.r_[at(ar, tt), at(br, tt[1:-1]), 40 * np.c_[np.cos(an), np.sin(an)]]
        tps = RBFInterpolator(src, dst, kernel='thin_plate_spline', smoothing=1e-3)
        sA = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[Lw, Lw[:1]], axis=0), axis=1))]; Ldz = np.interp(np.linspace(0, sA[-1], 2400, endpoint=False), sA, np.r_[Lz, Lz[:1]]); Ld = resample(Lw, 2400)
        off = Ldz - samp(Rf['Z'], tps(Ld))      # (what the Reference's depth must be shifted by to meet this head's lash line, along the lash line)
        dr, jn = cKDTree(Ld).query(GP); inside = mpath.Path(Lw).contains_points(GP); dd = np.where(inside, 0.0, dr)
        # the offset carried out from the lash line as a harmonic function
        dir_ = dr < 0.75 * rs; un = np.nonzero(~dir_)[0]; dk = np.nonzero(dir_)[0]; Of = np.zeros(Hf * Wf); Of[dk] = off[jn[dk]]
        Of[un] = spl.spsolve(Lr[un][:, un].tocsc(), -Lr[un][:, dk] @ Of[dk])
        pr = tps(GP); wl = ss(P['SOFT0'], P['SOFT1'], dd) * ss(0.0, -1.5, GP[:, 1] - np.interp(GP[:, 0], bw[0][:, 0], bw[0][:, 1]))
        Zt = samp(Rf['Z'], pr) * (1 - wl) + samp(Rf['Z2'], pr) * wl + Of; cov = samp(Rf['cover'].astype(float), pr) > 0.5
        tx = (GP[:, 0] - Lw[:, 0].min()) / np.ptp(Lw[:, 0]); wc = ss(P['MED0'], P['MED1'], tx) * ss(1 - P['CORNER0'], 1 - P['CORNER1'], tx)
        # the frame fit
        okr = ok0; insR = inside.reshape(Hf, Wf); covR = cov.reshape(Hf, Wf) & okr; Mk = covR & ~insR & (dd.reshape(Hf, Wf) > P['D0']); fsg = P['FRAME_SIG'] / rs
        den = ndimage.gaussian_filter(Mk.astype(float), fsg); Gs = ndimage.gaussian_filter(np.where(Mk, (Zt - H0f.ravel()).reshape(Hf, Wf), 0.0), fsg) / np.maximum(den, 1e-6)
        Mc = ndimage.binary_fill_holes(covR | insR); dIn = ndimage.distance_transform_edt(Mc) * rs; dOut = ndimage.distance_transform_edt(~Mc) * rs
        kn = (dIn >= P['FRAME_IN']) & (den >= 0.2) & Mk; zr_ = dOut >= P['FRAME_OUT']; zr_[0] = True; zr_[-1] = True; zr_[:, -1] = True
        G = np.where(kn, Gs, 0.0).ravel(); gi_ = np.nonzero(~(kn | zr_).ravel())[0]; gk_ = np.nonzero((kn | zr_).ravel())[0]
        G[gi_] = spl.splu(A3[gi_][:, gi_].tocsc()).solve(-A3[gi_][:, gk_] @ G[gk_]); G = G.reshape(Hf, Wf) * P['FRAME'] * ss(1.0, P['D0'], dd).reshape(Hf, Wf); H0f = H0f + G      # (none at the lash line: where the band keeps this head's own corner, the corner stays on its lash line)
        band = (dd <= P['D0']) & cov; Zk = H0f.ravel().copy(); Zk[band] = (H0f.ravel() + (Zt - H0f.ravel()) * wc)[band]
        # the fill's zone: where stages 2 and 5 were free, outside the band, as a region of the raster
        svi = np.nonzero(sk & (Q5[:, 2] > -30) & (np.abs(Q5[:, 0]) < 50) & (np.abs(Q5[:, 1]) < 50) & (V5[:, 0] * s > -1e-6))[0]; fz = (free | freeA)[svi]
        fz = np.ones_like(fz) if (P['LIVE'] or P['ZD'] > 0) else fz; dn, nn = cKDTree(Q5[svi][:, :2]).query(GP); zone = (fz[nn] & (dn < 1.5) & ~band & ~inside & ok0.ravel()).reshape(Hf, Wf)
        zone = ndimage.binary_opening(ndimage.binary_closing(zone, iterations=3), iterations=3) & ~band.reshape(Hf, Wf) & ~inside.reshape(Hf, Wf) & ok0
        zone = ndimage.binary_fill_holes(zone | band.reshape(Hf, Wf) | inside.reshape(Hf, Wf)) & ~band.reshape(Hf, Wf) & ~inside.reshape(Hf, Wf) & ok0      # (no slivers of the old surface left between the band and the fill)
        if P['ZD'] > 0:      # the zone by distance to the lash line, not by the baked free flags (what a live stage has to do)
            zone = (dd.reshape(Hf, Wf) <= P['ZD']) & ~band.reshape(Hf, Wf) & ~inside.reshape(Hf, Wf) & ok0; zone = ndimage.binary_fill_holes(zone | band.reshape(Hf, Wf) | inside.reshape(Hf, Wf)) & ~band.reshape(Hf, Wf) & ~inside.reshape(Hf, Wf) & ok0
        zone[:4] = False; zone[-4:] = False; zone[:, :4] = False; zone[:, -4:] = False
        if P['LIVE']:
            # LIVE form (the page's runtime stage): no baked flags, no solve. Everything is a function of the distance to the lash line:
            # lid band to D0 (Reference depth plus the lash offset, which is Gaussian-weighted from the lash points, not harmonic),
            # then a smoothstep blend out to ZW onto the head's own depth (tangent-continuous at both ends, as the bi-harmonic fill was).
            wzn = 1 - ss(P['D0'], P['ZW'], dd); Ofs = np.zeros(Hf * Wf); wsum = np.zeros(Hf * Wf); sg = P['OFS']
            for ch in range(0, Hf * Wf, 20000):
                q = GP[ch:ch + 20000]; dq_ = ((q[:, None, 0] - Ld[None, ::6, 0]) ** 2 + (q[:, None, 1] - Ld[None, ::6, 1]) ** 2); ww = np.exp(-dq_ / (2 * sg * sg)) + 1e-12
                Ofs[ch:ch + 20000] = (ww * off[None, ::6]).sum(1) / ww.sum(1)
            Ztl = samp(Rf['Z'], pr) * (1 - wl) + samp(Rf['Z2'], pr) * wl + Ofs
            Zk = H0f.ravel() + (Ztl - H0f.ravel()) * wc * wzn
            zone = (wzn > 0) & ~inside.reshape(Hf, Wf).ravel() & ok0.ravel(); zone = zone.reshape(Hf, Wf); band = ((dd <= P['D0']) & (wzn > 0)); Zf = Zk.reshape(Hf, Wf); Of = Ofs
        else:
          zi = np.nonzero(zone.ravel())[0]; zk_ = np.nonzero(~zone.ravel())[0]; Zf = Zk.copy()
          Zf[zi] = spl.splu(A3[zi][:, zi].tocsc()).solve(-A3[zi][:, zk_] @ Zk[zk_]); Zf = Zf.reshape(Hf, Wf)
        # every skin point of the band or the zone takes the field's depth at its place
        act = (zone | band.reshape(Hf, Wf)).astype(float); pts = Q5[svi]; inA = ndimage.map_coordinates(act, cell(pts), order=0, mode='nearest') > 0.5
        d2, _ = cKDTree(Ld).query(pts[:, :2]); outl = ~mpath.Path(Lw).contains_points(pts[:, :2]); rg = ring_of[svi]
        inb = (pts[:, 0] > X0 + 1) & (pts[:, 0] < X1 - 1) & (pts[:, 1] > Y0 + 1) & (pts[:, 1] < Y1 - 1)      # (inside the raster: past it the look-up would clamp to its border)
        tk = inA & inb & outl & (fz | (rg >= 0)) & ((rg < 0) | (rg <= P['NSKIN'] - 2)); znew = ndimage.map_coordinates(Zf, cell(pts), order=3, mode='nearest')
        wz = ss(0.3, 0.9, d2) * tk      # (the last 0.9 mm to the lash line keeps stage 4's depth: nearest is the lash point itself there)
        gadd = ndimage.map_coordinates(G, cell(pts), order=3, mode='nearest') * ((pts[:, 0] < X1) & (pts[:, 1] > Y0) & (pts[:, 1] < Y1) & outl & ((rg < 0) | (rg <= P['NSKIN'] - 2)))
        V7[svi, 2] = V5[svi, 2] + gadd * (1 - wz) * ss(0.3, 0.9, d2) + (znew + C[2] - V5[svi, 2]) * wz      # (off the band and the fill, the held face moves by the frame fit alone)
        mv = np.abs(V7[svi, 2] - V5[svi, 2])[tk]
        rf[s] = dict(zone_cells=int(zone.sum()), band_cells=int(band.sum()), points=int(tk.sum()), dz_p50=float(np.median(mv)), dz_p95=float(np.percentile(mv, 95)), dz_max=float(mv.max()), offset_range=[float(off.min()), float(off.max())], frame_range=[float(G.min()), float(G.max())], frame_cells=int(len(gi_)))
        if s == 1: np.savez_compressed(DBG.replace('.npz', '_field.npz'), Zf=Zf, H0=H0f, G=G, zone=zone, band=band.reshape(Hf, Wf), Of=Of.reshape(Hf, Wf), ext=[X0, X1, Y0, Y1, rs])
    rep['field'] = rf; np.savez_compressed(f7, V7=V7, rep=json.dumps(rf)); rep['stages']['field'] = round(time.time() - t, 1)
V5r = V5; V5 = V7
Vn = V5[inv]
dv = Vn - V0; dv[np.linalg.norm(dv, axis=1) < 1e-4] = 0; mv = np.linalg.norm(dv, axis=1); rep['free'] = [int(freeA.sum()), int(free.sum())]; rep['moved_max'] = float(mv.max()); rep['moved_p95'] = float(np.percentile(mv[mv > 0], 95))
ix = np.nonzero(mv > P['DQ'])[0].astype(np.int32); dqv = np.round(dv[ix] / P['DQ']).astype(np.int16)
Jb = np.array(json.load(open(BASE))['base'], float); hq = np.floor(Jb * 1e4 + 0.5).astype(np.int64); hb = int((hq * (np.arange(len(hq)) % 251 + 1) % 1000000007).sum() % 1000000007)      # (the baseline's checksum: the page refuses a table solved on another baseline)
json.dump(dict(n=int(n0), h=hb, dq=P['DQ'], i=base64.b64encode(ix.tobytes()).decode(), d=base64.b64encode(dqv.tobytes()).decode()), open(OUT, 'w'))
np.savez_compressed(DBG, VR=Vraw, V=Vbase, VA=VA, VL=VL, V2=V5, V6=V5r, V5=V5s, F=F, free=free | freeA, inv=inv, lash=lash)
rep['table_points'] = int(len(ix)); rep['total_s'] = round(time.time() - t_all, 1); rep['params'] = P; print(json.dumps(rep))
