# The Reference eye's caruncle seated in this baseline's inner corner (John 2026-12-11: "caruncle read as too big and the
# lids do not fold over it, rethink how they are connected"). Cuts and a front-view cover map showed the builder's caruncle
# is a 4.8 x 5.1 mm sheet cut to fit exactly inside the opening (3% of it under lid skin), while the Reference's is a
# 52.8 mm2 body (at this ball's scale) whose upper, lower and nasal parts lie behind the lids (60% hidden).
# The Reference's caruncle is taken through the same lash-line map the lids use (creator_surround_solve.py, stage 4):
# its xy goes to this head by the inverse thin-plate map of lash line to lash line, and its depth is carried relative to the
# lash line (this head's lash line depth there, plus the Reference's own depth below it). Mirrored in the page for the other eye.
#   python3 creator_caruncle_fit.py BASE.json DEBUG.npz OUT.json
import sys, json, numpy as np
BASE_, DBG_, OUT_ = sys.argv[1:4]
src_ = open(__file__.replace('creator_caruncle_fit.py', 'creator_surround_solve.py')).read().split('# ---- stage 1: weld')[0]
sys.argv = ['x', BASE_, '/tmp/_unused.json', '/tmp/_unused.npz']; exec(src_)
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
CELL = float(os.environ.get('CAR_CELL', '0.3'))
J = json.load(open(BASE_)); S_ = J['S']; HH = J['HH']; BALL = np.array([S_['cx'], S_['cz'], -S_['cy'], S_['r']]) * 219 / HH
d = np.load(DBG_); VR, V, inv, lash = d['VR'], d['V'], d['inv'], d['lash']; V0 = VR[inv]
Lw0 = (V0[lash[0]] - BALL[:3])[:, :2]; R1 = reference(REF, 1.0); kref = np.ptp(Lw0[:, 0]) / np.ptp(R1['lip'][:, 0]); Rf = reference(REF, kref)
C = BALL[:3]; li = lash[0]; Lw = (V0[li] - C)[:, :2]; Lz = (V[inv[li]] - C)[:, 2]
aw, bw = arcs(Lw); ar, br = arcs(Rf['lip']); tt = np.linspace(0, 1, 40); an = np.linspace(0, 2 * np.pi, 24, endpoint=False)
src = np.r_[at(aw, tt), at(bw, tt[1:-1]), 40 * np.c_[np.cos(an), np.sin(an)]]; dst = np.r_[at(ar, tt), at(br, tt[1:-1]), 40 * np.c_[np.cos(an), np.sin(an)]]
tps = RBFInterpolator(src, dst, kernel='thin_plate_spline', smoothing=1e-3); itps = RBFInterpolator(dst, src, kernel='thin_plate_spline', smoothing=1e-3)
sA = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[Lw, Lw[:1]], axis=0), axis=1))]; Ldz = np.interp(np.linspace(0, sA[-1], 2400, endpoint=False), sA, np.r_[Lz, Lz[:1]]); Ld = resample(Lw, 2400)
R = np.load(REF); cv = (R['carV'].astype(float) - R['centre']) * kref; cf = R['carF']; cu = R['carU'].astype(float)
xy = itps(cv[:, :2]); _, jn = cKDTree(Ld).query(xy); prl = tps(Ld[jn])
z = Ldz[jn] + cv[:, 2] - samp(Rf['Z'], prl)
# depth: relative to the lash line, as the lids are, the caruncle came out under this head's ball (the corners' lash line sits
# differently over the two balls). Where it lies over the ball it is seated as the Reference seats it: its standoff over its own
# ball, put over this one (r = 12). Further out, past the ball's edge, the lash-line depth and the tuck below hold.
rb = float(BALL[3]); rR = Rf['r']; rho_r = np.hypot(cv[:, 0], cv[:, 1]); so = cv[:, 2] - np.sqrt(np.maximum(rR ** 2 - rho_r ** 2, 0))
rho = np.hypot(xy[:, 0], xy[:, 1]); zb = np.sqrt(np.maximum(rb ** 2 - rho ** 2, 0)) + so
wb = ss(rb - 0.3, rb - 2.5, rho); z = z * (1 - wb) + zb * wb
X = np.c_[xy, z]
# tuck: the part of the caruncle that would stand in front of lid or nose-wall skin is put just behind it (the Reference's
# skin lies in front of its caruncle there; this head's corner skin, built apart from it, may not). TUCK mm behind the skin.
TUCK = float(os.environ.get('CAR_TUCK', '0.4')); Fh = d['F']; Vs = d['V2'] - C
def _zb(Vq, Fq, x0, x1, y0, y1, res=0.05):
    W = int((x1 - x0) / res); Hh = int((y1 - y0) / res); Z = np.full((Hh, W), -1e9)
    cen = Vq[Fq].mean(1); m = (cen[:, 0] > x0 - 2) & (cen[:, 0] < x1 + 2) & (cen[:, 1] > y0 - 2) & (cen[:, 1] < y1 + 2) & (cen[:, 2] > -5)
    for t in Fq[m]:
        Pq = Vq[t]; xs = (Pq[:, 0] - x0) / res; ys = (Pq[:, 1] - y0) / res
        i0 = max(int(np.floor(xs.min())), 0); i1 = min(int(np.ceil(xs.max())), W - 1); j0 = max(int(np.floor(ys.min())), 0); j1 = min(int(np.ceil(ys.max())), Hh - 1)
        if i1 < i0 or j1 < j0: continue
        gx, gy = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1)); dd_ = (xs[1] - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (ys[1] - ys[0])
        if abs(dd_) < 1e-12: continue
        l1 = ((gx - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (gy - ys[0])) / dd_; l2 = ((xs[1] - xs[0]) * (gy - ys[0]) - (gx - xs[0]) * (ys[1] - ys[0])) / dd_; l0 = 1 - l1 - l2
        mk = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9); zz = l0 * Pq[0, 2] + l1 * Pq[1, 2] + l2 * Pq[2, 2]; sub = Z[j0:j1 + 1, i0:i1 + 1]; sub[mk] = np.maximum(sub[mk], zz[mk])
    return Z
bx0, bx1, by0, by1 = -22.0, -3.0, -14.0, 8.0
Zs = _zb(Vs, Fh, bx0, bx1, by0, by1); _cc = [(xy[:, 1] - by0) / 0.05 - 0.5, (xy[:, 0] - bx0) / 0.05 - 0.5]; gz = ndimage.map_coordinates(Zs, _cc, order=0, mode='nearest')
nt = (gz > -1e8) & (z > gz - TUCK) & (xy[:, 0] < -9.0)      # (only the nasal part; the lids' own edge is not tucked)
z = np.where(nt, gz - TUCK, z); print('tucked %d of %d caruncle points' % (nt.sum(), len(z)))
X = np.c_[xy, z]
# vertex clustering for the page (CELL mm): the page needs ~1.5k points, not 29k
key = np.floor(X / CELL).astype(np.int64); _, first, ci = np.unique(key, axis=0, return_index=True, return_inverse=True); ci = ci.ravel()
nc = ci.max() + 1; Xc = np.zeros((nc, 3)); uc = np.zeros(nc); cnt = np.bincount(ci, minlength=nc)
for k in range(3): Xc[:, k] = np.bincount(ci, weights=X[:, k], minlength=nc) / cnt
uc = np.bincount(ci, weights=cu, minlength=nc) / cnt
T = ci[cf]; T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]; Ts = np.sort(T, axis=1); _, ui = np.unique(Ts, axis=0, return_index=True); T = T[np.sort(ui)]
used = np.unique(T); rm = -np.ones(nc, int); rm[used] = np.arange(len(used)); Xc = Xc[used]; uc = uc[used]; T = rm[T]
json.dump(dict(k=float(kref), n=int(len(Xc)), p=[[round(float(a), 3) for a in r] for r in Xc], u=[round(float(a), 3) for a in uc], f=T.tolist()), open(OUT_, 'w'))
print('kref %.4f  verts %d -> %d  tris %d -> %d' % (kref, len(cv), len(Xc), len(cf), len(T)))
print('seated caruncle (x nasal-negative, up, forward) mm: x %.2f..%.2f  up %.2f..%.2f  fwd %.2f..%.2f' % (*[v for k in range(3) for v in (Xc[:, k].min(), Xc[:, k].max())],))
