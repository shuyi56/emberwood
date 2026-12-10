# The eye's surround as one surface (John 2026-12-10, "not fixed, read more": arcs below-outside each eye and a line
# up past the outer corner, both on the old eye band's 15 mm edge, where the eye patch overlapped the creator's head).
# Two stages, each cached on disk by its inputs:
#   1. fuse: the built eye (lids out to RC mm from the opening) is cut into the head and stitched to it along one loop,
#      so the face is one welded mesh with no overlapping patch and no patch edge;
#   2. fill: the surround, from the lids' roll (D0) out to an edge set by anatomy, is solved on the surface itself as the
#      tri-Laplacian fill of the positions (cotangent weights from the fused mesh; Botsch and Sorkine 2008, "On linear
#      variational surface deformation methods": the k-harmonic fill is C(k-1) at its boundary), so it holds where the
#      face turns away from the front (the front-view height field overshot 4 to 8 mm there).
# The edge of the fill (front-view distance from the opening, by direction): below, the cheek's high point, 24 mm
# (lower lid margin to lid-cheek junction 10.4 mm, Fezza and Massry; the cheek's fat laps over the rim, Collar et al.);
# outward, past the lateral orbital rim into the temple, 20 mm (rim 7.4 mm outside the outer corner here; the corner's
# tendon sits on Whitnall's tubercle 4 to 5 mm inside the rim, EyeWiki "Bony anatomy of the orbit"); above, the brow,
# 18 mm (3 mm past the old patch edge); toward the nose, 17 mm (the nasal side wall and its groove stay the creator's).
#   python3 ref_periorbital_fuse.py HEAD.npz EYE_JOINED.npz OUT.npz [--quick]
import numpy as np, sys, os, hashlib, json, time, trimesh, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.ndimage import distance_transform_edt, map_coordinates
from matplotlib import path as mpath
HEAD, EYE, OUT = sys.argv[1:4]
P = dict(RC=13.5, D0=11.0, RCMED=13.5, D0MED=11.0, DOWN=24.0, OUT=19.0, UP=18.0, IN=17.0, K=3, NOSE=(12.5, 18.5, 88.0, 106.0))      # (RC 9 and D0 5.5, round 1: the fill of a wide ring over the face's turning corner pillowed out 2 mm beside the eye; the eye's own band out to 11 mm is the front fill of ref_eye_join and is kept, so the surface fill only spans the old seam, 11 to 18-24 mm)
CACHE = os.environ.get('PERIORBITAL_CACHE', '/mnt/project-files/face-sculpt-study/cache/periorbital')
os.makedirs(CACHE, exist_ok=True)
def fhash(*parts):
    h = hashlib.sha1()
    for p in parts:
        h.update(open(p, 'rb').read() if isinstance(p, str) and os.path.isfile(p) else json.dumps(p, sort_keys=True).encode())
    return h.hexdigest()[:16]
CODE = fhash(__file__)
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
o = np.array([29.69, 115.15, 79.26])
E = np.load(EYE); L = E['loopxy'].astype(float); cen = L.mean(0)
def dopen_front(Q):      # front-view distance from the opening, eye-local points
    x0, x1, y0, y1, rs = -60, 60, -60, 50, 0.2; W = int((x1 - x0) / rs); H = int((y1 - y0) / rs)
    gx, gy = np.meshgrid(x0 + (np.arange(W) + 0.5) * rs, y1 - (np.arange(H) + 0.5) * rs)
    D = distance_transform_edt(~mpath.Path(L).contains_points(np.c_[gx.ravel(), gy.ravel()]).reshape(H, W)) * rs
    return map_coordinates(D, [(y1 - Q[:, 1]) / rs - 0.5, (Q[:, 0] - x0) / rs - 0.5], order=1, mode='nearest')
def wmed(Q):
    th = np.arctan2(Q[:, 1] - cen[1], Q[:, 0] - cen[0]); return ss(-0.35, -0.8, np.cos(th)) * ss(0.5, 0.1, np.sin(th))      # (the nose side and below it; above, the inner brow and the upper orbit stay the eye's)
def rc(Q): return P['RC'] + (P['RCMED'] - P['RC']) * wmed(Q)
def d0(Q): return P['D0'] + (P['D0MED'] - P['D0']) * wmed(Q)
def dout(Q):      # the fill's edge by direction (outer corner at +x local)
    th = np.arctan2(Q[:, 1] - cen[1], Q[:, 0] - cen[0]); c, s = np.cos(th), np.sin(th)
    w_dn = ss(0.0, 0.6, -s); w_up = ss(0.0, 0.6, s); w_out = ss(0.0, 0.7, c) * (1 - w_dn) * (1 - w_up); w_in = ss(0.0, 0.7, -c) * (1 - w_dn) * (1 - w_up)
    wsum = w_dn + w_up + w_out + w_in + 1e-9
    base = (P['DOWN'] * w_dn + P['UP'] * w_up + P['OUT'] * w_out + P['IN'] * w_in) / wsum
    # below and to the nose side the cheek's groove stays: the downward reach fades to IN toward the nose
    return np.where((s < 0) & (c < 0), P['IN'] + (base - P['IN']) * ss(-0.75, -0.25, c), base)
def loops(F, n):
    e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True); be = u[cnt == 1]
    return [np.array(c) for c in trimesh.graph.connected_components(be, min_len=3)], be
def order_loop(c, be):
    s = set(c.tolist()); adj = {}
    for a, b in be:
        if a in s: adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    start = c[0]; seq = [start]; prev = None; cur = start
    while True:
        nx = [v for v in adj[cur] if v != prev]
        if not nx: break
        nxt = nx[0]
        if nxt == start: break
        seq.append(nxt); prev, cur = cur, nxt
        if len(seq) > len(c) + 5: break
    return np.array(seq)
def stitch(V, A, B):      # zipper two closed loops (vertex index arrays) by angle round the eye, A inside B
    def par(ix):
        q = V[ix]; ang = np.arctan2(q[:, 1] - cy, q[:, 0] - cx); return ang
    cx, cy = V[A, 0].mean(), V[A, 1].mean()
    aA, aB = par(A), par(B)
    if np.mean(np.diff(np.unwrap(aA))) < 0: A, aA = A[::-1], aA[::-1]
    if np.mean(np.diff(np.unwrap(aB))) < 0: B, aB = B[::-1], aB[::-1]
    i0 = np.argmin(aA); j0 = np.argmin(np.abs(np.angle(np.exp(1j * (aB - aA[i0])))))
    A = np.roll(A, -i0); B = np.roll(B, -j0)
    tA = np.unwrap(par(A)); tA -= tA[0]; tB = np.unwrap(par(B)); tB -= tB[0]
    tA = np.r_[tA, 2 * np.pi]; tB = np.r_[tB, 2 * np.pi]; A = np.r_[A, A[0]]; B = np.r_[B, B[0]]
    i = j = 0; T = []
    while i < len(A) - 1 or j < len(B) - 1:
        if j >= len(B) - 1 or (i < len(A) - 1 and tA[i + 1] <= tB[j + 1]): T.append((A[i], A[i + 1], B[j])); i += 1
        else: T.append((A[i], B[j + 1], B[j])); j += 1
    return np.array(T)
t_all = time.time(); rep = dict(stages={})
# ---- stage 1: fuse ----
k1 = fhash(HEAD, EYE, {k: P[k] for k in ('RC', 'RCMED')}, CODE); f1 = os.path.join(CACHE, 'fuse_' + k1 + '.npz')
t = time.time()
if os.path.exists(f1):
    d = np.load(f1); V, F, Dv, side = d['V'], d['F'], d['D'], d['side']; rep['stages']['fuse'] = 'cached'
else:
    h = np.load(HEAD); HV = h['V'].astype(float); HF = h['F']
    key = np.round(HV / 0.01).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
    Vh = np.zeros((inv.max() + 1, 3)); Vh[inv] = HV; Fh = inv[HF]      # (the head welded: the export repeats points on seams)
    SV = E['skinV'].astype(float); SF = E['skinF'][:, ::-1]; dp = E['dopen'].astype(float)      # (the patch wound outward)
    Vs = [Vh]; Fs = []; Ds = [np.full(len(Vh), 99.0)]; sides = [np.zeros(len(Vh), int)]
    keepH = np.ones(len(Fh), bool)
    for s in (1, -1):
        Q = (Vh - o * [s, 1, 1]) * [s, 1, 1]; dh = dopen_front(Q); front = (Q[:, 2] > -25) & (np.abs(Q[:, 0]) < 45) & (np.abs(Q[:, 1]) < 40)
        Ds[0] = np.where(front, np.minimum(Ds[0], dh), Ds[0]); sides[0] = np.where(front & (dh < 30), s, sides[0])
        keepH &= ~((front & (dh < rc(Q))) [Fh].any(1))
    Fh = Fh[keepH]
    used = np.unique(Fh); remap = -np.ones(len(Vh), int); remap[used] = np.arange(len(used))
    Vs = [Vh[used]]; Fs = [remap[Fh]]; Ds = [Ds[0][used]]; sides = [sides[0][used]]
    for s in (1, -1):
        kp = (dp[SF] < rc(SV)[SF]).all(1); FF = SF[kp] if s == 1 else SF[kp][:, ::-1]
        u = np.unique(FF); rm = -np.ones(len(SV), int); rm[u] = np.arange(len(u))
        Pw = SV[u] * [s, 1, 1] + o * [s, 1, 1]; off = sum(len(v) for v in Vs)
        Vs.append(Pw); Fs.append(rm[FF] + off); Ds.append(dp[u]); sides.append(np.full(len(u), s))
    V = np.vstack(Vs); F = np.vstack(Fs); Dv = np.concatenate(Ds); side = np.concatenate(sides)
    lp, be = loops(F, len(V))
    for s in (1, -1):
        cand = [order_loop(c, be) for c in lp if (side[c] == s).all() or ((side[c] == s).mean() > 0.5)]
        # the patch's outer loop (patch points, D near RC) and the head's hole (head points round it)
        nH = len(Vs[0])
        pl = [c for c in cand if (c >= nH).all() and np.median(Dv[c]) > P['RCMED'] - 1.5]
        hl = [c for c in cand if (c < nH).all()]
        A = max(pl, key=len); B = min(hl, key=lambda c: abs(np.median(Dv[c]) - np.median(rc((V[c] - o * [s, 1, 1]) * [s, 1, 1]))))
        Q = (V - o * [s, 1, 1]) * [s, 1, 1]
        T = stitch(Q, A, B)
        # wind the strip like its neighbours (outward)
        n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); nz = (n * [s, 1, 1])[:, 2]
        if np.median(nz) < 0: T = T[:, ::-1]
        F = np.vstack([F, T])
    lp2, _ = loops(F, len(V))
    rep['open_loops_after_fuse'] = [int(len(c)) for c in lp2]
    np.savez_compressed(f1, V=V, F=F, D=Dv, side=side); rep['stages']['fuse'] = round(time.time() - t, 1)
# ---- stage 2: fill ----
k2 = fhash(f1, P, CODE); f2 = os.path.join(CACHE, 'fill_' + k2 + '.npz'); t = time.time()
if os.path.exists(f2):
    V2 = np.load(f2)['V']; rep['stages']['fill'] = 'cached'
else:
    m = trimesh.Trimesh(V, F, process=False)
    # cotangent weights (clamped at a small positive value: the stitch strip has thin triangles) and lumped areas
    def cot(a, b, c):
        u = V[a] - V[c]; w = V[b] - V[c]; return np.einsum('ij,ij->i', u, w) / np.maximum(np.linalg.norm(np.cross(u, w), axis=1), 1e-9)
    i, j, k = F[:, 0], F[:, 1], F[:, 2]
    ck, ci, cj = cot(i, j, k), cot(j, k, i), cot(k, i, j)
    I = np.r_[i, j, j, k, k, i]; J = np.r_[j, i, k, j, i, k]; Wt = 0.5 * np.clip(np.r_[ck, ck, ci, ci, cj, cj], 1e-3, 1e3)
    n = len(V); C = sp.csr_matrix((Wt, (I, J)), shape=(n, n)); C = C - sp.diags(np.asarray(C.sum(1)).ravel())
    area = np.zeros(n); np.add.at(area, F.ravel(), np.repeat(m.area_faces / 3, 3)); Mi = sp.diags(1 / np.maximum(area, 1e-6))
    Lp = Mi @ C; A = Lp
    for _ in range(P['K'] - 1): A = Lp @ A
    A = A.tocsr()
    free = np.zeros(n, bool)
    for s in (1, -1):
        Q = (V - o * [s, 1, 1]) * [s, 1, 1]; front = (Q[:, 2] > -25) & (np.abs(Q[:, 0]) < 45) & (np.abs(Q[:, 1]) < 40)
        dq = dopen_front(Q); free |= front & (dq > d0(Q)) & (dq < dout(Q))
    # the nose's border on the cheek (John 2026-12-10, a shadow down the side of the nose from the inner corner): the
    # creator lays its solid nose on the face's grid and the two meet along a line 15 to 16 mm from the midline, a 25
    # degree turn within 2 mm from the inner corner down to the wing, every version and both sides. In life the side wall
    # runs into the cheek in one concave sweep; the only crease is the alar groove round the wing (below y 88, kept).
    # That band is solved with the rest.
    xa, xb, ya, yb = P['NOSE']; ax_ = np.abs(V[:, 0])
    free |= (ax_ > xa) & (ax_ < xb) & (V[:, 1] > ya) & (V[:, 1] < yb) & (V[:, 2] > 60)
    fr = np.nonzero(free)[0]; fx = np.nonzero(~free)[0]
    Aff = A[fr][:, fr].tocsc(); rhs = -A[fr][:, fx] @ V[fx]
    lu = spl.splu(Aff); V2 = V.copy(); V2[fr] = np.column_stack([lu.solve(rhs[:, c]) for c in range(3)])
    rep['free'] = int(len(fr)); rep['moved_max'] = float(np.linalg.norm(V2 - V, axis=1).max())
    np.savez_compressed(f2, V=V2); rep['stages']['fill'] = round(time.time() - t, 1)
np.savez_compressed(OUT, V=V2, F=F, o=o, ballV=E['ballV'], ballF=E['ballF'], carV=E['carV'], carF=E['carF'])
rep['total_s'] = round(time.time() - t_all, 1); rep['params'] = P; print(json.dumps(rep))
