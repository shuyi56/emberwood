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
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dump'); ap.add_argument('comp'); ap.add_argument('out'); ap.add_argument('--name', default='v31'); a = ap.parse_args()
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
    q = np.round(off / P['DQ']).astype(np.int32); keep = np.nonzero(np.abs(q).max(1) > 0)[0]
    assert np.abs(q).max() < 32767
    rep = dict(name=a.name, n=int(len(A)), moved=int(len(keep)), max_mm=float(np.linalg.norm(off, axis=1).max()),
               p95_mm=float(np.percentile(np.linalg.norm(off[keep], axis=1), 95)), masked=int((w < 0.5).sum()),
               dist_p95_kept=float(np.percentile(dd[w > 0.5], 95)))
    tab = dict(name=a.name, n=int(len(A)), dq=P['DQ'], i=base64.b64encode(keep.astype('<i4').tobytes()).decode(),
               d=base64.b64encode(q[keep].astype('<i2').tobytes()).decode(), src=a.comp, key=hashlib.sha1(open(a.comp, 'rb').read()).hexdigest()[:12])
    json.dump(tab, open(a.out, 'w')); print(json.dumps(rep))
