# Carry a composed head (our face-structure build, mm) back into the Face Creator as a table of per-vertex offsets on
# the creator's own head (John 2026-12-10, "Export to face creator with new face and lighting"). The creator builds the
# same head, vertex for vertex, for the same face and sliders (a dump of today's Reference with lipUpper 0.8 and
# lipLower 1.5 matches the dump the build started from to 0.0), so each creator vertex is moved to its closest point on
# our surface. A vertex whose closest point is farther than MAXD, or whose normal turns more than 60 degrees from the
# surface it lands on (the lid's lining, the mouth's inside, the nostril), keeps its place; the weight fades over FADE so
# no step is left at the mask's edge.
#   python3 ref_creator_export.py DUMP.json COMPOSED.npz OUT.json [--name v31]
import json, sys, numpy as np, argparse, hashlib, base64
from scipy.spatial import cKDTree
sys.path.insert(0, __file__.rsplit('/', 1)[0])
MM = 219 / 8.6
P = dict(EYE_R=(14.0, 20.0), MAXD=2.5, FADE=(1.5, 2.5), NDOT=(0.5, 0.7), DQ=0.002, SMOOTH=3)      # (mm; EXPERIMENTAL, set from the offsets' spread)
def closest_on_tris(p, a, b, c):
    ab = b - a; ac = c - a; ap = p - a
    d1 = (ab * ap).sum(-1); d2 = (ac * ap).sum(-1); bp = p - b; d3 = (ab * bp).sum(-1); d4 = (ac * bp).sum(-1)
    cp_ = p - c; d5 = (ab * cp_).sum(-1); d6 = (ac * cp_).sum(-1)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) < 1e-18, 1e-18, va + vb + vc); v = vb / den; w = vc / den
    out = a + ab * v[..., None] + ac * w[..., None]
    def seg(x, y, t): return x + (y - x) * np.clip(t, 0, 1)[..., None]
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0); t = d1 / np.where(d1 - d3 == 0, 1e-18, d1 - d3); out = np.where(m[..., None], seg(a, b, t), out)
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0); t = d2 / np.where(d2 - d6 == 0, 1e-18, d2 - d6); out = np.where(m[..., None], seg(a, c, t), out)
    m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0); t = (d4 - d3) / np.where((d4 - d3) + (d5 - d6) == 0, 1e-18, (d4 - d3) + (d5 - d6)); out = np.where(m[..., None], seg(b, c, t), out)
    out = np.where(((d1 <= 0) & (d2 <= 0))[..., None], a, out); out = np.where(((d3 >= 0) & (d4 <= d3))[..., None], b, out); out = np.where(((d6 >= 0) & (d5 <= d6))[..., None], c, out)
    return out
def vnormals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for k in range(3): np.add.at(N, F[:, k], fn)
    return N / (np.linalg.norm(N, axis=1)[:, None] + 1e-12), fn / (np.linalg.norm(fn, axis=1)[:, None] + 1e-12)
def sm(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def eye_warp_targets(A, FA, NA, V, F, B, BF, o, P):
    """Our eye region mapped onto the creator's by the two openings (the creator keeps its own vertices and topology):
    each opening is where the eyeball shows from the front (its skin's frontmost depth more than 0.2 mm behind the
    ball's, rasterised at 0.1 mm); the lids are read as heights over the corner-to-corner span (t 0 at the inner corner,
    1 at the outer), and a thin-plate spline in the front plane takes the creator's lid line onto ours point for point,
    held to identity on rings 20 and 26 mm round the eye. A creator vertex near the eye that faces forward goes to the
    warped place across and up, at our skin's frontmost depth there. Returns targets and a mask of those vertices."""
    from scipy.interpolate import RBFInterpolator
    from scipy.ndimage import distance_transform_edt
    import zbuf as ZB
    h = 0.1; x0, y0 = o[0] - 24, o[1] - 16; W_, H_ = int(48 / h) + 1, int(32 / h) + 1
    def rast(Pp, T):
        Z = np.full((H_, W_), -1e9); Tr = Pp[T]
        m = (Tr[:, :, 0].max(1) >= x0) & (Tr[:, :, 0].min(1) <= x0 + 48) & (Tr[:, :, 1].max(1) >= y0) & (Tr[:, :, 1].min(1) <= y0 + 32)
        for a, b, c in Tr[m]:
            i0 = max(0, int(np.ceil((min(a[0], b[0], c[0]) - x0) / h))); i1 = min(W_ - 1, int(np.floor((max(a[0], b[0], c[0]) - x0) / h)))
            j0 = max(0, int(np.ceil((min(a[1], b[1], c[1]) - y0) / h))); j1 = min(H_ - 1, int(np.floor((max(a[1], b[1], c[1]) - y0) / h)))
            if i1 < i0 or j1 < j0: continue
            xs = x0 + np.arange(i0, i1 + 1) * h; ys = y0 + np.arange(j0, j1 + 1) * h; X, Y = np.meshgrid(xs, ys)
            d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(d) < 1e-12: continue
            l1 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / d; l2 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / d; l3 = 1 - l1 - l2
            ins = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9); z = l1 * a[2] + l2 * b[2] + l3 * c[2]
            sub = Z[j0:j1 + 1, i0:i1 + 1]; Z[j0:j1 + 1, i0:i1 + 1] = np.where(ins & (z > sub), z, sub)
        return Z
    Zb = rast(B, BF); Zc = rast(A, FA); Zo = rast(V, F); Zbc = np.where(Zb > -1e8, Zb + P.get('BALL_DZ', 0.0), Zb)      # (the creator's ball sits BALL_DZ in front of ours)
    Mc = (Zbc > -1e8) & (Zbc > Zc + 0.2); Mo = (Zb > -1e8) & (Zb > Zo + 0.2)
    def lids(M):
        cols = np.nonzero(M.any(0))[0]; xs = x0 + cols * h; top = np.array([np.nonzero(M[:, c])[0].max() for c in cols]) * h + y0; bot = np.array([np.nonzero(M[:, c])[0].min() for c in cols]) * h + y0
        t = (xs - xs[0]) / (xs[-1] - xs[0]); ts = np.linspace(0.03, 0.97, 25)
        return np.c_[xs[0], 0.5 * (top[0] + bot[0])], np.c_[xs[-1], 0.5 * (top[-1] + bot[-1])], np.c_[np.interp(ts, t, xs), np.interp(ts, t, top)], np.c_[np.interp(ts, t, xs), np.interp(ts, t, bot)]
    lc = lids(Mc); lo = lids(Mo)
    src = np.vstack(lc); dst = np.vstack(lo); ec = np.array([o[0], o[1]])
    # the margins: from the opening outward to where the skin faces the front (normal's forward part over 0.6, from the
    # raster's slopes). The creator's lid margin shows 0.6 to 1.7 mm wide from the front, ours 0.1 to 0.4 (a steeper,
    # thinner edge); the creator paints its waterline on that band and its lashes just outside it, so its front edge is
    # matched to ours too, or the paint lands 1 to 2 mm out on our skin (John 2026-12-10, "fix the caruncle and eyelids mapping")
    from scipy.ndimage import median_filter
    def front_edge(Z, lid, up):
        Zs = np.where(Z > -1e8, Z, np.nan); gy, gx = np.gradient(Zs, h); N = 1 / np.sqrt(1 + gx ** 2 + gy ** 2); out = []
        for x, y in lid:
            c = int(round((x - x0) / h)); j = int(round((y - y0) / h)); st = 1 if up else -1; k = 0
            while 0 <= j + st * (k + 1) < N.shape[0] and k < 40 and not (N[j + st * (k + 1), c] > 0.6): k += 1
            out.append(min(max((k + 1) * h, 0.1), 2.5))
        b = median_filter(np.array(out), 5, mode='nearest'); return np.c_[lid[:, 0], lid[:, 1] + (b if up else -b)]
    fc = [front_edge(Zc, lc[2], True), front_edge(Zc, lc[3], False)]; fo = [front_edge(Zo, lo[2], True), front_edge(Zo, lo[3], False)]
    if P.get('MARGIN', 0): src = np.vstack([src] + fc); dst = np.vstack([dst] + fo)      # (off: pairs 0.1 mm apart on ours and 1.5 mm on the creator's folded the thin-plate spline at the inner corner, 2026-12-10 round 3)
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False); ring = np.vstack([ec + R * np.c_[np.cos(ang), np.sin(ang)] for R in (20.0, 26.0)])
    tps = RBFInterpolator(np.vstack([src, ring]), np.vstack([dst - src, np.zeros_like(ring)]), kernel='thin_plate_spline')
    # our frontmost depth with the opening's hole filled from its nearest skin
    bad = Zo < o[2] - 25; ii = distance_transform_edt(bad, return_distances=False, return_indices=True); Zf = Zo[tuple(ii)]
    mid = o[0] - 29.7; sgn = np.where(A[:, 0] >= mid, 1.0, -1.0); Ax = np.where(sgn > 0, A[:, 0], 2 * mid - A[:, 0])
    rr = np.hypot(Ax - ec[0], A[:, 1] - ec[1]); near = (rr < 24) & (np.abs(A[:, 1] - ec[1]) < 15.5) & (np.abs(Ax - ec[0]) < 23.5)      # (inside the raster)
    q = np.c_[Ax[near], A[near, 1]]; q2 = q + tps(q)
    zi = np.clip(np.round((q2[:, 1] - y0) / h).astype(int), 0, H_ - 1); xi = np.clip(np.round((q2[:, 0] - x0) / h).astype(int), 0, W_ - 1)
    from scipy.ndimage import map_coordinates
    zt = map_coordinates(Zf, [(q2[:, 1] - y0) / h, (q2[:, 0] - x0) / h], order=1, mode='nearest')
    # hidden: inside the creator's opening and behind the ball's front, or facing away (the lining, the lid's margin)
    hid = map_coordinates(Mc.astype(float), [(q[:, 1] - y0) / h, (q[:, 0] - x0) / h], order=0) > 0.5
    zbq = map_coordinates(np.where(Zbc > -1e8, Zbc, -1e9), [(q[:, 1] - y0) / h, (q[:, 0] - x0) / h], order=0)
    front = (NA[near, 2] > 0.3) & ~(hid & (A[near, 2] < zbq - 0.05))
    T = A.copy(); idx = np.nonzero(near)[0]
    T[idx, 0] = np.where(sgn[idx] > 0, q2[:, 0], 2 * mid - q2[:, 0]); T[idx, 1] = q2[:, 1]; T[idx, 2] = zt
    # the lid's margin and lining (facing away, or behind the ball's front) take the same warp across and up, so the
    # creator's painted lash line, waterline and liner stay on the margin, and the depth change of the nearest mapped
    # skin (a first try filled them from the skin round them instead, and the paint drifted 1 to 2 mm off the margin)
    fi_, hi_ = idx[front], idx[~front]
    if len(hi_) and len(fi_):
        _, nn = cKDTree(A[fi_]).query(A[hi_], k=4); dz = (T[fi_, 2] - A[fi_, 2])[nn].mean(1)
        T[hi_, 2] = A[hi_, 2] + dz
    ok = np.zeros(len(A), bool); ok[idx] = True
    rep = dict(creator_open=[float(lc[0][0, 0] - o[0]), float(lc[1][0, 0] - o[0])], ours_open=[float(lo[0][0, 0] - o[0]), float(lo[1][0, 0] - o[0])],
               mapped=int(ok.sum()), lid_move_max=float(np.abs(dst - src).max()))
    return T, ok, rr, rep


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dump'); ap.add_argument('comp'); ap.add_argument('out'); ap.add_argument('--name', default='v31'); ap.add_argument('--eye-ball', default=None, help='the creator\'s +x ball, centre x y z and radius in mm (from its eye mesh): the creator then scales and moves its balls onto ours, so our lids, built round our ball, fit'); ap.add_argument('--creator-eyes', default=None, help='a dump of the creator\'s eye meshes (eyes.cjs), for the caruncle'); ap.add_argument('--car', type=int, default=493); ap.add_argument('--eyes', action='store_true', help='map our lids onto the creator\'s by the openings (John 2026-12-10, "fix the eye rendering on the face creator, properly map it")'); a = ap.parse_args()
    D = json.load(open(a.dump)); A = np.array(D['v'], float).reshape(-1, 3) * MM; FA = np.array(D['f']).reshape(-1, 3)
    C = np.load(a.comp); V = C['V'].astype(float); F = C['F']
    NA, _ = vnormals(A, FA); _, FN = vnormals(V, F)
    vf = [[] for _ in range(len(V))]
    for fi, f in enumerate(F):
        for v_ in f: vf[v_].append(fi)
    _, nv = cKDTree(V).query(A, k=6); mx = 60
    cand = np.full((len(A), mx), -1)
    for i in range(len(A)):
        fl = list(dict.fromkeys(sum((vf[v_] for v_ in nv[i]), [])))[:mx]; cand[i, :len(fl)] = fl
    cm = cand >= 0; cf = np.where(cm, cand, 0); cp = np.zeros_like(A); dd = np.zeros(len(A)); nd = np.zeros(len(A))
    for s in range(0, len(A), 20000):
        sl = slice(s, s + 20000); T = V[F[cf[sl]]]
        Pp = closest_on_tris(A[sl, None, :], T[:, :, 0], T[:, :, 1], T[:, :, 2])
        dist = np.where(cm[sl], np.linalg.norm(Pp - A[sl, None, :], axis=-1), 1e9); j = dist.argmin(1); r = np.arange(len(j))
        cp[sl] = Pp[r, j]; dd[sl] = dist[r, j]; nd[sl] = (FN[cf[sl][r, j]] * NA[sl]).sum(1)
    w = (1 - sm(*P['FADE'], dd)) * sm(*P['NDOT'], nd)
    # round each eye the creator keeps its own lids and the skin they sit in: our eye build has another opening, and
    # its lid and orbit forms laid round the creator's lids printed an oval ridge (first export). Inside EYE_R the
    # offsets are the harmonic fill below, so that region only rides with the face round it.
    o = C['o'].astype(float); Xm = A[:, 0] - o[0] + 29.7; Ym = A[:, 1] - o[1]
    rr = np.hypot(np.abs(Xm) - 30.0, Ym); w = w * sm(*P['EYE_R'], rr)
    if a.eyes:      # the eye region by the openings' map: forward-facing creator vertices onto our lids; the lining by the fill
        Tg, okm, rr2, erep = eye_warp_targets(A, FA, NA, V, F, C['ballV'].astype(float) + o, C['ballF'], o, P); print(json.dumps(erep))
        we = (1 - sm(18.0, 24.0, rr2)) * okm
        cp = np.where(okm[:, None], Tg * we[:, None] + cp * (1 - we[:, None]), cp); w = np.where(okm, np.maximum(w, 1.0 * okm), w)
    off = (cp - A) * w[:, None]
    # the mask's edge eased: a few rounds of averaging the weight over the creator's own edges, then the offset scaled
    nb = [[] for _ in range(len(A))]
    for f in FA:
        for i in range(3): nb[f[i]].append(f[(i + 1) % 3]); nb[f[i]].append(f[(i + 2) % 3])
    ws = w.copy()
    for _ in range(P['SMOOTH']): ws = np.minimum(w, np.array([ws[n].mean() if n else 0 for n in nb]) * 0.5 + ws * 0.5)
    # where the creator's own lids stay (our build's lids are another shape), they still move with the skin round them:
    # the offset there is the harmonic fill of the offsets outside (Laplace on the creator's edges, solved), blended by
    # the weight, so the lids ride along and no ring is left at the mask's edge (a first export left an oval ridge)
    import scipy.sparse as sp, scipy.sparse.linalg as sl
    raw = cp - A; fixed = ws > 0.999; free = np.nonzero(~fixed)[0]
    if len(free):
        rows, cols = [], []
        for i in free:
            for j in set(nb[i]): rows.append(i); cols.append(j)
        Wm = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(A), len(A)))
        deg = np.asarray(Wm.sum(1)).ravel(); fi = {v: k for k, v in enumerate(free)}
        Lff = (sp.diags(deg[free] + 1e-6) - Wm[free][:, free]).tocsc(); Bfx = Wm[free][:, np.nonzero(fixed)[0]]      # (+1e-6: a piece with no fixed neighbour stays at 0)
        H = np.zeros_like(A); H[fixed] = raw[fixed]
        for c in range(3): H[free, c] = sl.spsolve(Lff, Bfx @ raw[fixed, c])
        off = raw * ws[:, None] + H * (1 - ws[:, None])
    else:
        off = raw * ws[:, None]
    # the export repeats points along seams (same place, other index): those take one offset
    key = np.round(A / 0.001).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
    acc = np.zeros((inv.max() + 1, 3)); cnt = np.zeros(inv.max() + 1); np.add.at(acc, inv, off); np.add.at(cnt, inv, 1); off = acc[inv] / cnt[inv, None]
    EYE = None
    if a.eye_ball:      # (our ball: the composed head's own, centre and radius by a sphere fit behind the cornea)
        cb = [float(v) for v in a.eye_ball.split(',')]; Bq = C['ballV'].astype(float) + o; Bq = Bq[(Bq[:, 0] > o[0] - 29.7) & (Bq[:, 2] < o[2] - 3)]
        Am = np.c_[2 * Bq, np.ones(len(Bq))]; c_ = np.linalg.lstsq(Am, (Bq ** 2).sum(1), rcond=None)[0]; ro = float(np.sqrt(c_[3] + c_[:3] @ c_[:3]))
        EYE = dict(c=[x / MM for x in cb[:3]], t=[float(x) / MM for x in c_[:3]], s=ro / cb[3]); print('eye ball: creator r %.2f mm, ours r %.2f, centre moved %s mm' % (cb[3], ro, np.round(c_[:3] - cb[:3], 2).tolist()))
    if a.eye_ball and a.creator_eyes:      # the creator's caruncle (the eye mesh's last CAR points) onto ours, after the ball's move
        EJ = json.load(open(a.creator_eyes)); Ev = [np.array(m['v'], float).reshape(-1, 3) * MM for m in EJ]; Ek = [k for k in range(len(Ev)) if Ev[k][:, 0].mean() > 0][0]
        car = Ev[Ek][-a.car:]; car2 = (car - np.array(cb[:3])) * EYE['s'] + c_[:3]
        cv = C['carV'].astype(float) + o; cf = C['carF']; keepf = (cv[cf][:, :, 0] > o[0] - 29.7).all(1); cf = cf[keepf]
        vf2 = [[] for _ in range(len(cv))]
        for fi, f in enumerate(cf):
            for v_ in f: vf2[v_].append(fi)
        _, nv2 = cKDTree(cv).query(car2, k=6); cand2 = np.full((len(car2), 60), -1)
        for i in range(len(car2)):
            fl = list(dict.fromkeys(sum((vf2[v_] for v_ in nv2[i]), [])))[:60]; cand2[i, :len(fl)] = fl
        cm2 = cand2 >= 0; T2 = cv[cf[np.where(cm2, cand2, 0)]]
        Pp2 = closest_on_tris(car2[:, None, :], T2[:, :, 0], T2[:, :, 1], T2[:, :, 2]); d2 = np.where(cm2, np.linalg.norm(Pp2 - car2[:, None, :], axis=-1), 1e9); j2 = d2.argmin(1)
        cpc = Pp2[np.arange(len(car2)), j2]; EYE['car'] = np.round((cpc - car2) / MM, 5).ravel().tolist()
        print('caruncle: %d points, moved max %.2f mm, mean %.2f' % (len(car2), np.linalg.norm(cpc - car2, axis=1).max(), np.linalg.norm(cpc - car2, axis=1).mean()))
    q = np.round(off / P['DQ']).astype(np.int32); keep = np.nonzero(np.abs(q).max(1) > 0)[0]
    assert np.abs(q).max() < 32767
    rep = dict(name=a.name, n=int(len(A)), moved=int(len(keep)), max_mm=float(np.linalg.norm(off, axis=1).max()),
               p95_mm=float(np.percentile(np.linalg.norm(off[keep], axis=1), 95)), masked=int((w < 0.5).sum()),
               dist_p95_kept=float(np.percentile(dd[w > 0.5], 95)))
    tab = dict(name=a.name, n=int(len(A)), dq=P['DQ'], eye=EYE, i=base64.b64encode(keep.astype('<i4').tobytes()).decode(),
               d=base64.b64encode(q[keep].astype('<i2').tobytes()).decode(), src=a.comp, key=hashlib.sha1(open(a.comp, 'rb').read()).hexdigest()[:12])
    json.dump(tab, open(a.out, 'w')); print(json.dumps(rep))
