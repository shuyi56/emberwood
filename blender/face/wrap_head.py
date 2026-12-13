"""The head's new topology: the MakeHuman base head wrapped onto the Blender head (John 2026-12-12: "retopology";
then, on the card, "Wrap the MakeHuman head (CC0)"; rejection 694 of the automatic QuadriFlow remesh, which sealed the
eye openings).

Source: MakeHuman's base mesh (makehumancommunity/makehuman, makehuman/data/3dobjs/base.obj, group 'body'; assets
released CC0 1.0, LICENSE.md part C), cut at the neck: all quads, concentric loops round the eyes and the mouth, the
ears joined to the head. Target: the Blender head (skull_build's skin cache, the head part with its two ear shells).

Method: optimal-step non-rigid ICP (Amberg, Romdhani, Vetter 2007, "Optimal Step Nonrigid ICP Algorithms for Surface
Registration", CVPR): one affine transform per source vertex, a stiffness term on the difference of neighbouring
transforms, closest-point data terms with distance and normal rejection, and landmark terms. Stiffness steps down
from loose to fine; at each step the correspondences are found again until the vertices stop moving. Landmarks are
whole curves where the topology must meet the anatomy exactly: the lid margin round each eye (matched by angle round
the eye centre in the face plane), plus single points at the nose tip, the deepest point of the mouth's parting on the
midline and the chin; the rest follows the surface. Then the result is projected onto the target (closest point).

Stages, cached on disk keyed on their inputs: source (the cut MakeHuman head), target (the Blender head),
landmarks, rigid (similarity from the landmarks), nicp, report.

    python3 blender/face/wrap_head.py --mh base.obj --skin SKIN.npz --out DIR
"""
import argparse, hashlib, inspect, json, os, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument('--mh', required=True, help='MakeHuman base.obj')
ap.add_argument('--skin', required=True, help='skull_build skin cache (head 84,619 points, then the two ears)')
ap.add_argument('--n-head', type=int, default=84619)
ap.add_argument('--out', required=True)
ap.add_argument('--cache', default=None)
ap.add_argument('--neck-cut', type=float, default=175.0, help='MakeHuman cut this many mm below its eye centres, past our neck base; the trim stage then cuts it on our neck cap plane')
ap.add_argument('--sub-mode', default='relax', choices=('relax', 'ray'), help='how the subdivided points go onto our skin')
ap.add_argument('--sub-relax', type=int, default=4, help='relax rounds on the subdivided mesh')
ap.add_argument('--levels', type=int, default=2, help='Catmull-Clark levels on the cage')
ap.add_argument('--relax', type=int, default=12, help='relax and project rounds (Botsch, Kobbelt 2004)')
ap.add_argument('--lid-rows', action='store_true', help='EXPERIMENTAL, off: hold the cage row by each lid on the anterior lid edge and re-space the strip rows (o27, o28: no gain on the eye sliders)')
ap.add_argument('--body', default=None, help="MakeHuman's whole body fitted onto the Blender body (the mannequin thread's mh-body.npz: V mm in its frame, Q on MakeHuman's 'body' group in base.obj order): wrap MakeHuman whole, the head onto ours, the body onto that fit, the skull base and neck free")
ap.add_argument('--fit', default=None, help='the mannequin fit (nape cache fit-*.pkl: c, s, t, mm_per_unit) that places our head in the body fit frame')
ap.add_argument('--b2page', default='/tmp/mo/b2page.npz')
ap.add_argument('--alphas', default='60,30,15,8,4,2,1', help='stiffness steps (Amberg 2007)')
args = ap.parse_args() if __name__ == '__main__' else None
if args:
    os.makedirs(args.out, exist_ok=True)
    CACHE = args.cache or os.path.join(args.out, 'cache'); os.makedirs(CACHE, exist_ok=True)
REPORT = dict(stages={})
EYE_C = np.array([30.55, 22.35, 67.07]); EYE_R = 12.1      # skull_build: eye_centre in the landmark frame less SHIFT (y 92.65, z -0.93); globe 24.2 mm


def skey(*p): return hashlib.sha1(repr(p).encode()).hexdigest()[:12]
def code_key(*n): return hashlib.sha1(''.join(inspect.getsource(globals()[k]) for k in n).encode()).hexdigest()[:12]
def file_key(f): st = os.stat(f); return skey(os.path.basename(f), st.st_size, int(st.st_mtime))


def staged(name, key, fn):
    t = time.time(); f = os.path.join(CACHE, '%s_%s.npz' % (name, key)); hit = os.path.exists(f)
    if hit: r = dict(np.load(f, allow_pickle=True))
    else: r = fn(); np.savez_compressed(f, **r)
    REPORT['stages'][name] = dict(cached=hit, seconds=round(time.time() - t, 2), key=key); print('wrap: %s %s %.1f s' % (name, 'cached' if hit else 'built', time.time() - t), flush=True)
    return r


def face_flood(Q, C, seed, ok):
    """faces reachable from seed across shared edges while ok(face)"""
    E = {}
    for f, q in enumerate(Q):
        for i in range(4): E.setdefault(tuple(sorted((q[i], q[(i + 1) % 4]))), []).append(f)
    adj = [[] for _ in Q]
    for fs in E.values():
        if len(fs) == 2: adj[fs[0]].append(fs[1]); adj[fs[1]].append(fs[0])
    seen = {seed}; st = [seed]
    while st:
        f = st.pop()
        for g in adj[f]:
            if g not in seen and ok(g): seen.add(g); st.append(g)
    return seen


SOCKET_DZ = 4.5      # mm in front of the eyeball's centre: the socket lining behind the lid margins (margins at 6.5 to 14.5)
LID_RIM = 0.3       # mm past MakeHuman's eye radius: its lid margin ring sits at +0.4 to +1.0, its tucked inner ring inside +0.2
MOUTH_OCC = 0.75     # the mouth bag: faces reachable from the back of the oral cavity through faces that see the room in
                     # front of them through less than a quarter of a 70-degree cone of rays (lips closed: the inner lip
                     # surfaces and the cavity are shut in, the outer lips and the furrow under the lower lip are not)


def occlusion(V, T, P, n_rays=24, cone=70.0, maxd=40.0, seed=0):
    """share of rays from each point, in a cone round +z (forward), that hit the mesh within maxd (Moller-Trumbore)"""
    rng = np.random.default_rng(seed); d = rng.normal(size=(n_rays * 8, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
    D = d[d[:, 2] > np.cos(np.radians(cone))][:n_rays]; A = V[T[:, 0]]; e1 = V[T[:, 1]] - A; e2 = V[T[:, 2]] - A; out = np.zeros(len(P))
    for k, o in enumerate(P):
        h = 0
        for r in D:
            p = np.cross(r, e2); det = (e1 * p).sum(1); ok = np.abs(det) > 1e-9; inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
            tv = o - A; u = (tv * p).sum(1) * inv; q = np.cross(tv, e1); v = (q * r).sum(1) * inv; t = (e2 * q).sum(1) * inv
            h += bool((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0.3) & (t < maxd)).any())
        out[k] = h / len(D)
    return out


def main_part(Q):
    """mask of the faces in the largest edge-connected part"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(Q); E = {}; r = []; c = []
    for f, q in enumerate(Q):
        for k in range(4):
            e = tuple(sorted((q[k], q[(k + 1) % 4])))
            if e in E: r.append(f); c.append(E[e])
            else: E[e] = f
    _, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
    return lab == np.bincount(lab).argmax()


def load_mh(path, neck_cut):
    V = []; F = []; g = None; grp = {}
    for ln in open(path):
        if ln.startswith('v '): V.append([float(x) for x in ln.split()[1:4]])
        elif ln.startswith('g '): g = ln.split()[1]
        elif ln.startswith('f '):
            ids = [int(x.split('/')[0]) - 1 for x in ln.split()[1:]]
            if g == 'body': F.append(ids)
            grp.setdefault(g, set()).update(ids)
    V = np.array(V) * 100.0; F = np.array(F)      # (decimetres to mm)
    eyes = [V[list(grp[k])].mean(0) for k in ('helper-l-eye', 'helper-r-eye')]; er = float(np.median(np.linalg.norm(V[list(grp['helper-l-eye'])] - eyes[0], axis=1)))
    ey = 0.5 * (eyes[0][1] + eyes[1][1]); keep = (V[F][:, :, 1] > ey - neck_cut).all(1); F = F[keep]
    # (the mouth bag and the eye sockets out: our head is closed lips and shallow lid pockets, so the new topology ends in
    # a mouth slit along the lip contact line and an opening at each lid margin, as game heads do)
    C = V[F].mean(1); drop = set()
    mid = np.where((np.abs(C[:, 0]) < 3) & (C[:, 1] > ey - 80) & (C[:, 1] < ey - 30) & (C[:, 2] > 50))[0]; seed = mid[np.argmin(C[mid, 2])]
    hd = C[:, 1] > ey - 175      # (the head and neck only: with MakeHuman whole the body is no part of the mouth)
    box = np.where((C[:, 1] < ey - 20) & (C[:, 2] > 20) & hd)[0]
    T = np.r_[F[hd][:, [0, 1, 2]], F[hd][:, [0, 2, 3]]]; occ = np.zeros(len(F)); occ[box] = occlusion(V, T, C[box] + 0.2 * np.array([0, 0, 1]))
    drop |= face_flood(F, C, seed, lambda f: occ[f] >= MOUTH_OCC)
    for c in eyes:
        near = np.where(np.linalg.norm(C - c, axis=1) < 20)[0]; seed = near[np.argmin(C[near, 2])]
        drop |= face_flood(F, C, seed, lambda f: C[f, 2] < c[2] + SOCKET_DZ and np.linalg.norm(C[f] - c) < 22)
        # (and the lid's inner ring that MakeHuman tucks behind its margin: our lids meet the globe at the margin and
        # fold into a shallow pocket, so the opening must end at the margin, or its tucked ring projects into the pocket
        # and folds back on itself, as in the first wrap's lower lid)
        dv = np.linalg.norm(V - c, axis=1); inner = (dv < er + LID_RIM) & (V[:, 2] > c[2])
        drop |= set(np.where(inner[F].any(1) & (np.linalg.norm(C - c, axis=1) < 22))[0].tolist())
    F = np.delete(F, sorted(drop), axis=0)
    F = F[main_part(F)]      # (pieces of the bag and pharynx the floods cut loose: only the outer skin's own part stays)
    used = np.unique(F); re = -np.ones(len(V), np.int64); re[used] = np.arange(len(used))
    return dict(V=V[used], Q=re[F], eyes=np.array(eyes), eye_r=er, dropped=len(drop))


def load_target(path, n_head):
    z = np.load(path); V = np.asarray(z['V'], float); F = np.asarray(z['F'], np.int64)
    used = np.unique(F); re = -np.ones(len(V), np.int64); re[used] = np.arange(len(used))
    V = V[used]; F = re[F]; is_ear = used >= n_head
    Fh = F[~is_ear[F].any(1)]; n = tri_normals(V, Fh); C = V[Fh].mean(1)
    cap = (n[:, 1] < -0.9) & (C[:, 1] < C[:, 1].min() + 15)      # (the flat cap that closes our neck: not skin)
    P = C[cap]; c0 = P.mean(0); pn = np.linalg.svd(P - c0)[2][2]; pn = pn if pn[1] < 0 else -pn
    Fs = Fh[~cap]; Cs = V[Fs].mean(1)
    lining = np.zeros(len(Fs), bool)
    for side in (1, -1): lining |= np.linalg.norm(Cs - EYE_C * [side, 1, 1], axis=1) < EYE_R      # (the lid pocket behind the
    #  eyeball's front: hidden by the eye, and no place for the new mesh, whose lid openings end at the margin)
    return dict(V=V, F=F, is_ear=is_ear, skin=Fs[~lining], skin_all=Fs, cap_c=c0, cap_n=pn)


def tri_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]


def vert_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for k in range(F.shape[1]): np.add.at(N, F[:, k], n)
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]


def quads_to_tris(Q): return np.r_[Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]


def boundary_loops(Q):
    E = np.sort(np.r_[Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]], 1); ue, c = np.unique(E, axis=0, return_counts=True); b = ue[c == 1]
    nb = {}
    for u, v in b: nb.setdefault(u, []).append(v); nb.setdefault(v, []).append(u)
    seen = set(); loops = []
    for s0 in nb:
        if s0 in seen: continue
        comp = []; st = [s0]
        while st:
            u = st.pop()
            if u in seen: continue
            seen.add(u); comp.append(u); st.extend(nb[u])
        loops.append(np.array(comp))
    return loops


def mean_curvature(V, F):
    """mean curvature per vertex, cotangent Laplacian (Meyer, Desbrun, Schroeder, Barr 2003), positive in a crease"""
    n = len(V); I = []; J = []; W = []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u = V[F[:, i]] - V[F[:, k]]; v = V[F[:, j]] - V[F[:, k]]
        w = 0.5 * (u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12); I += [F[:, i], F[:, j]]; J += [F[:, j], F[:, i]]; W += [w, w]
    L = sp.coo_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(n, n)).tocsr(); L = L - sp.diags(np.asarray(L.sum(1)).ravel())
    A = np.zeros(n); ar = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    for k in range(3): np.add.at(A, F[:, k], ar / 3)
    N = vert_normals(V, F); return ((L @ V) / np.maximum(A, 1e-9)[:, None] * N).sum(1) / 2, N


def lip_seam(T):
    """the line where our closed lips meet: for each x across the mouth, the vertex of strongest crease (mean
    curvature) on the front of the mouth; the corner is where that crease fades below 0.15 per mm"""
    head = ~T['is_ear']; F = T['F'][head[T['F']].all(1)]; V = T['V']; H, N = mean_curvature(V, F)
    m = (V[:, 1] > -58) & (V[:, 1] < -36) & (V[:, 2] > 70) & (N[:, 2] > 0.2) & head
    xs = np.arange(0, 32, 0.5); P = []; corner = None
    for x in xs:
        i = np.where(m & (np.abs(V[:, 0] - x) < 0.5))[0]
        if len(i) == 0: continue
        j = i[np.argmax(H[i])]
        if H[j] < 0.15: corner = x; break
        P.append(V[j])
    P = np.array(P); P = np.r_[P[::-1] * [-1, 1, 1], P[1:]]
    return P, corner


def margin_points(V, c, r, band, side):
    d = np.linalg.norm(V - c, axis=1); return np.where((d < r + band) & (V[:, 2] > c[2]))[0]


def ell_angle(P, c, side):
    x = side * (P[:, 0] - c[0]); y = P[:, 1] - c[1]
    ax = 0.5 * (x.max() - x.min()); cx = 0.5 * (x.max() + x.min()); ay = 0.5 * (y.max() - y.min()); cy = 0.5 * (y.max() + y.min())
    return np.arctan2((y - cy) / ay, (x - cx) / ax)


def lid_margin(T, side):
    """our lid margin: the curve where the lid skin meets the eyeball. The posterior lid margin rests on the globe
    (Gray's Anatomy, the eyelids: the margin's inner edge lies against the eye, with the tear film between), so on our
    head it is the crossing of the skin with the globe's sphere (centre EYE_C, radius EYE_R) in front of the centre: one
    crossing per angle round the opening, a single clean ring. (A first try took the front-most skin seen from ahead;
    it jumped between the margin's inner and outer edges, 2.5 mm apart, and folded the lid's first row of quads.)
    Returns the crossing points ordered by angle round the opening."""
    c = EYE_C * [side, 1, 1]; V = T['V']; S = T['skin_all']
    E = np.unique(np.sort(np.r_[S[:, [0, 1]], S[:, [1, 2]], S[:, [2, 0]]], 1), axis=0)
    sd = np.linalg.norm(V - c, axis=1) - EYE_R; m = sd[E[:, 0]] * sd[E[:, 1]] < 0
    a, b = E[m, 0], E[m, 1]; t = sd[a] / (sd[a] - sd[b]); X = V[a] + t[:, None] * (V[b] - V[a]); X = X[X[:, 2] > c[2]]
    ang = np.arctan2(X[:, 1] - c[1], side * (X[:, 0] - c[0])); return X[np.argsort(ang)]


LID_STRIP = 3.0    # mm along our skin from the lid margin's posterior edge (where the lid meets the eyeball) to its
#                    anterior edge, where the lid turns forward. Measured on our head in 48 radial cuts round the right
#                    eye: 2.2 to 3.6 mm (median 3.0) on the lower lid, where the edge is a clear corner; the upper lid's
#                    edge is rounded and read 4 to 5.7 mm, past it. Anatomy gives about 2 mm (Entokey, Anatomy of the
#                    Eyelids); our sculpt's lids are thicker, and the mesh must follow the sculpt, so 3.0 mm


def lid_anterior(T, side, M, n=96):
    """the lid's anterior edge: for each angle round the eye, the point LID_STRIP mm along our skin from the posterior
    margin M, walking forward (away from the eyeball) in the radial cut through the eye's forward axis"""
    c = EYE_C * [side, 1, 1]; V = T['V']; S = T['skin_all']; S = S[np.linalg.norm(V[S].mean(1) - c, axis=1) < 26]; out = []
    am = np.arctan2(M[:, 1] - c[1], side * (M[:, 0] - c[0]))
    for a in np.linspace(-np.pi, np.pi, n, endpoint=False):
        u = np.array([side * np.cos(a), np.sin(a), 0.0]); nrm = np.cross(u, [0, 0, 1.0]); sd = (V - c) @ nrm; segs = []
        for f in S:
            d = sd[f]; pts = []
            for k in range(3):
                x, y = d[k], d[(k + 1) % 3]
                if x * y < 0: t = x / (x - y); pts.append(V[f[k]] + t * (V[f[(k + 1) % 3]] - V[f[k]]))
            if len(pts) == 2 and ((np.array(pts) - c) @ u > 0).all(): segs.append(pts)
        if not segs: continue
        segs = np.array(segs); P = M[np.argmin(np.abs(np.angle(np.exp(1j * (am - a)))))]
        pts = segs.reshape(-1, 3); start = pts[np.argmax(np.linalg.norm(pts - P, axis=1))]; used = np.zeros(len(segs), bool)
        i = np.argmin(np.linalg.norm(pts - start, axis=1)); line = [segs[i // 2][i % 2], segs[i // 2][1 - i % 2]]; used[i // 2] = True
        for _ in range(600):
            dd = np.linalg.norm(segs - line[-1], axis=2); dd[used] = 9e9; j, k = np.unravel_index(np.argmin(dd), dd.shape)
            if dd[j, k] > 1e-4: break
            used[j] = True; line.append(segs[j][1 - k])
        L = np.array(line); i = np.argmin(np.linalg.norm(L - P, axis=1)); br = [L[i:], L[:i + 1][::-1]]
        def ahead(B):
            if len(B) < 3: return -1e9
            ar = np.r_[0, np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))]; j = min(np.searchsorted(ar, 2.0), len(B) - 1); return B[j, 2] + 0.3 * ((B[j] - c) @ u)
        B = max(br, key=ahead); B = np.r_[[P], B]; ar = np.r_[0, np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))]
        if ar[-1] < LID_STRIP: continue
        out.append([np.interp(LID_STRIP, ar, B[:, j]) for j in range(3)])
    out = np.array(out); return np.r_[out, out[:1]]


def ell_rad(P, c, side):
    x = side * (P[:, 0] - c[0]); y = P[:, 1] - c[1]
    ax = 0.5 * (x.max() - x.min()); cx = 0.5 * (x.max() + x.min()); ay = 0.5 * (y.max() - y.min()); cy = 0.5 * (y.max() + y.min())
    return np.hypot((x - cx) / ax, (y - cy) / ay)


def landmarks(S, T):
    """matched landmark points (source vertex index, target point): each lid opening of the new topology onto our lid
    margin (by angle on each opening's ellipse, so the corners meet), its mouth slit onto our lip seam (by x scaled to
    the corners), the nose tip and the chin"""
    pairs = []; loops = boundary_loops(S['Q']); V = S['V']; curves = []; ant = []
    for side in (1, -1):
        cs = S['eyes'][np.argmax(side * S['eyes'][:, 0])]
        lp = min(loops, key=lambda l: np.linalg.norm(V[l].mean(0) - cs))      # (the opening's edge, which is the lid margin)
        ct = EYE_C * [side, 1, 1]; M = lid_margin(T, side); curves.append(np.r_[M, M[:1]]); ant.append(lid_anterior(T, side, M))
        sa = ell_angle(V[lp], cs, side); ta = ell_angle(M, ct, side)
        for j, a in zip(lp, sa):
            k = np.argmin(np.abs(np.angle(np.exp(1j * (ta - a))))); pairs.append((j, M[k]))
    seam, corner = lip_seam(T)
    ey = S['eyes'][:, 1].mean(); ml = max([l for l in loops if abs(V[l, 1].mean() - (ey - 60)) < 25 and abs(V[l, 0].mean()) < 8], key=lambda l: V[l, 2].mean())      # (the lip slit: the front-most loop at mouth height)
    hw = np.abs(V[ml, 0]).max()
    for j in ml:
        x = V[j, 0] / hw * corner; k = np.argmin(np.abs(seam[:, 0] - x)); pairs.append((j, seam[k]))
    def midline_max_z(P, ylo, yhi):
        m = (np.abs(P[:, 0]) < 1.5) & (P[:, 1] > ylo) & (P[:, 1] < yhi); i = np.where(m)[0]; return i[np.argmax(P[i, 2])]
    tey = EYE_C[1]
    pairs.append((midline_max_z(V, ey - 70, ey - 20), T['V'][midline_max_z(T['V'], tey - 70, tey - 20)]))
    pairs.append((midline_max_z(V, ey - 130, ey - 95), T['V'][midline_max_z(T['V'], tey - 130, tey - 95)]))
    i = np.array([p[0] for p in pairs]); P = np.array([p[1] for p in pairs])
    curves.append(seam)
    return dict(i=i, P=P, corner=np.float64(corner), n_loops=np.int64(len(loops)), curve_r=curves[0], curve_l=curves[1], curve_mouth=curves[2], ant_r=ant[0], ant_l=ant[1])


def similarity(A, B):
    ma, mb = A.mean(0), B.mean(0); X = A - ma; Y = B - mb; U, S, Vt = np.linalg.svd(X.T @ Y); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; s = (S * np.diag(D)).sum() / (X ** 2).sum(); return s, R, mb - s * ma @ R


# MakeHuman whole (--body): the head is laid on ours above the head cut, the body is held on the mannequin thread's fit
# of MakeHuman onto the Blender body below the neck base, and between the two the skull base and neck keep MakeHuman's
# own shape under the NICP stiffness (John 2026-12-13, on the mannequin thread's card: "One mesh: wrap onto whole
# MakeHuman"; rejections 697 to 704, the stitched nape). Our head, measured on its midline (skin cache, x within 2 mm):
# crown y 120.8, menton about y -95 (the chin's underside turns into the throat between y -90 and -100), so a head
# height HH of 215.8 mm, chin to crown (the creator's head is 219 mm, NOSE_LIFE.head_h).
MENTON_Y, HH_MM = -95.0, 215.8
# The head cut, the mannequin thread's (mh_body.py MH_HEAD_CUT_FRONT and _BACK, in HH from the chin: back 0.42 HH up,
# front 0.05 HH under the chin), above the band where our head's back drops straight to its stump (on our midline the
# back turns in from z -92 at y 35 to z -60 at y -40, then drops straight to y -130). A line in the midline plane through
# (y, z) = back (-95 + 0.42 HH, -84: the back of the head at that height) and front (-95 - 0.05 HH, 40: the throat).
HEAD_CUT_BACK, HEAD_CUT_FRONT = (MENTON_Y + 0.42 * HH_MM, -84.0), (MENTON_Y - 0.05 * HH_MM, 40.0)
# The body is held on the fit below the neck base: the Blender rig's NeckBase joint, 65 mm (0.30 HH) under the chin, at
# the clavicles (the mannequin thread's measure). Its skin was built for the old Blender head, so the neck above it is
# left to MakeHuman's own shape.
NECK_BASE_Y = MENTON_Y - 65.0
BODY = 7           # point label: MakeHuman's own skull base, neck and body below the head cut, left where the NICP put it
#                    (not laid on our head skin). Carried down the subdivision like a tuck label, so it stays put there.
PAGE_HH = 8.6      # the creator page's head-height unit (tools/mannequin/nape.py)


def above_head_cut(V):
    (yb, zb), (yf, zf) = HEAD_CUT_BACK, HEAD_CUT_FRONT
    return V[:, 1] > yb + (V[:, 2] - zb) * (yf - yb) / (zf - zb)


def body_frame(b2page, fit):
    """our head frame (Blender mm) to the mannequin's body frame (mm, z up, facing -y) and back, as mh_body.py places our
    head: page = s (V - mb) R + mw, head heights = (x, -z, y) / PAGE_HH, body = ((H - c) s + t) mm"""
    import pickle
    b = dict(np.load(b2page)); F = pickle.load(open(fit, 'rb')); c = np.array(F['c']); t = np.array(F['t']); sf = float(F['s']); mm = float(F['mm_per_unit'])
    def to_body(V):
        P = float(b['s']) * (V - b['mb']) @ b['R'] + b['mw']; H = np.c_[P[:, 0], -P[:, 2], P[:, 1]] / PAGE_HH; return ((H - c) * sf + t) * mm
    def to_ours(X):
        H = (X / mm - t) / sf + c; P = np.c_[H[:, 0], H[:, 2], -H[:, 1]] * PAGE_HH; return (P - b['mw']) @ np.asarray(b['R']).T / float(b['s']) + b['mb']
    return to_body, to_ours


def body_targets(mh_path, Vsrc, body_path, to_ours):
    """the source points below the neck base and their places on the body fit, in our frame (the fit's points are
    MakeHuman's 'body' group vertices in base.obj order, so each source point has its own)"""
    V = np.array([[float(x) for x in ln.split()[1:4]] for ln in open(mh_path) if ln.startswith('v ')]) * 100.0
    d, o = cKDTree(V).query(Vsrc); o = np.where(d < 1e-6, o, -1)
    F = []; g = None
    for ln in open(mh_path):
        if ln.startswith('g '): g = ln.split()[1]
        elif ln.startswith('f ') and g == 'body': F.append([int(x.split('/')[0]) - 1 for x in ln.split()[1:]])
    ub = np.unique(np.array(F)); bix = -np.ones(len(V), np.int64); bix[ub] = np.arange(len(ub))
    BV = to_ours(np.load(body_path)['V']); j = np.where(o >= 0, bix[np.maximum(o, 0)], -1)
    P = np.where((j >= 0)[:, None], BV[np.maximum(j, 0)], np.nan); i = np.where((j >= 0) & (P[:, 1] < NECK_BASE_Y))[0]
    return dict(i=i, P=P[i])


def nicp(S, T, L, alphas, body=None):
    V0 = S['V'].copy(); n = len(V0); Q = S['Q']
    E = np.unique(np.sort(np.r_[Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]], 1), axis=0); m = len(E)
    M = sp.coo_matrix((np.r_[-np.ones(m), np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[E[:, 0], E[:, 1]])), shape=(m, n)).tocsr()
    G = sp.diags([1.0, 1.0, 1.0, 1.0])      # (gamma 1: the affine and the translation parts weighed alike, mm scale)
    MG = sp.kron(M, G).tocsr()
    Dm = sp.lil_matrix((n, 4 * n))
    Vh = np.c_[V0, np.ones(n)]
    D = sp.csr_matrix((Vh.ravel(), (np.repeat(np.arange(n), 4), np.arange(4 * n))), shape=(n, 4 * n))
    TV = T['V']; TN = vert_normals(TV, T['F']); on = np.unique(T['skin']); tree = cKDTree(TV[on])      # (head skin only: not the ear shells, not the neck cap)
    X = np.tile(np.r_[np.eye(3), np.zeros((1, 3))], (n, 1))
    DL = D[L['i']]; UL = L['P']; log = []
    if body is not None: DL = sp.vstack([DL, D[body['i']]]).tocsr(); UL = np.r_[UL, body['P']]      # (the body held on its fit)
    for a in alphas:
        beta = max(1.0, a / 4.0)
        for it in range(6):
            V = D @ X; N = vert_normals(V, quads_to_tris(Q))
            d, j = tree.query(V); j = on[j]; U = TV[j]; ok = (d < 8.0) & ((N * TN[j]).sum(1) > 0.3)
            if body is not None: ok &= above_head_cut(V)      # (no data below the head cut: the skull base and neck are free)
            w = ok.astype(float)
            A = sp.vstack([a * MG, sp.diags(w) @ D, beta * DL]).tocsr(); B = np.r_[np.zeros((4 * m, 3)), w[:, None] * U, beta * UL]
            AtA = (A.T @ A).tocsc(); AtB = A.T @ B
            Xn = np.column_stack([spl.spsolve(AtA, AtB[:, k]) for k in range(3)])
            dx = np.abs(D @ Xn - D @ X).max(); X = Xn
            log.append(dict(alpha=a, it=it, kept=float(ok.mean()), move=float(dx), dist_p50=float(np.median(d)), dist_p95=float(np.percentile(d, 95))))
            print('wrap: nicp alpha %g it %d kept %.3f move %.3f dist p50 %.3f p95 %.3f' % (a, it, ok.mean(), dx, np.median(d), np.percentile(d, 95)), flush=True)
            if dx < 0.05: break
    V = D @ X
    if body is not None: V[body['i']] = body['P']      # (and laid exactly on it: the fit's own points)
    return dict(V=V, Q=Q, log=np.array(json.dumps(log)))


def closest_on_tris(P, V, F, k=12, with_tri=False):
    """closest points on a triangle mesh: the triangles round each query's k nearest vertices, then the exact point to
    triangle distance (Ericson, Real-Time Collision Detection, 5.1.5)"""
    inc = [[] for _ in range(len(V))]
    for t, f in enumerate(F):
        for v in f: inc[v].append(t)
    on = np.array([len(x) > 0 for x in inc]); idx = np.where(on)[0]      # (only points that belong to a triangle of F)
    _, nn = cKDTree(V[idx]).query(P, k=k); nn = idx[nn]; out = np.zeros_like(P); dist = np.full(len(P), np.inf); tri = np.zeros(len(P), np.int64)
    for q in range(len(P)):
        ts = np.unique(np.concatenate([inc[v] for v in nn[q]]).astype(np.int64))
        if len(ts) == 0: continue
        A, B, C = V[F[ts, 0]], V[F[ts, 1]], V[F[ts, 2]]; X = cp_tri(P[q], A, B, C); d = np.linalg.norm(X - P[q], axis=1); i = d.argmin()
        out[q] = X[i]; dist[q] = d[i]; tri[q] = ts[i]
    return (out, dist, tri) if with_tri else (out, dist)


def cp_tri(p, a, b, c):
    ab = b - a; ac = c - a; ap = p - a
    d1 = (ab * ap).sum(1); d2 = (ac * ap).sum(1)
    bp = p - b; d3 = (ab * bp).sum(1); d4 = (ac * bp).sum(1)
    cpv = p - c; d5 = (ab * cpv).sum(1); d6 = (ac * cpv).sum(1)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    den = np.maximum(va + vb + vc, 1e-18); v = vb / den; w = vc / den; res = a + ab * v[:, None] + ac * w[:, None]
    m = (d1 <= 0) & (d2 <= 0); res[m] = a[m]
    m = (d3 >= 0) & (d4 <= d3); res[m] = b[m]
    m = (d6 >= 0) & (d5 <= d6); res[m] = c[m]
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0); t = d1 / np.maximum(d1 - d3, 1e-18); res[m] = (a + ab * t[:, None])[m]
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0); t = d2 / np.maximum(d2 - d6, 1e-18); res[m] = (a + ac * t[:, None])[m]
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0); t = (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-18); res[m] = (b + (c - b) * t[:, None])[m]
    return res


def project(W, T):
    """the wrapped points onto the target surface (closest point on its triangles), the last step of a wrap"""
    P, d = closest_on_tris(W['V'], T['V'], T['F']); return dict(V=P, Q=W['Q'], d=d)


TUCK0 = 4          # point labels: 0 skin, 1 and 2 the right and left lid margins, 3 the lip seam, 4 to 6 their tucks
TUCK_LID = 1.5     # mm the lid opening is carried on past the margin, round the eyeball and behind it. Reallusion's face
#                    topology guide: the inner lid rims follow the inner lid edge and may take extra depth to fit the
#                    eyeball. 1.5 mm is under the 2 mm thickness of the lid margin (Anatomy of the Eyelids, Entokey).
#                    EXPERIMENTAL
TUCK_LIP = 2.0     # mm the mouth slit is carried back into the head behind the closed lips. Reallusion: the lips' inner
#                    edge loop is where the lips curve into the mouth, not pulled far in. EXPERIMENTAL
EAR_GROW = 0      # rings of quads cut round the ear as well (EXPERIMENTAL: chosen by the flip count at the ear's back root)
EAR_OFF = 2.0      # mm: a wrapped point this far off our head skin, out at the side of the head, is MakeHuman's ear


def trim(W, T, L):
    """cut the wrapped mesh where ours ends: below the plane of our neck cap, and MakeHuman's ears (ours are separate
    shells laid over the side of the head, as the creator draws them), then close each ear hole with a patch"""
    V = W['V']; Q = W['Q']
    whole = args is not None and args.body
    below = ((V - T['cap_c']) @ T['cap_n'] > -0.5) if not whole else np.zeros(len(V), bool)      # (MakeHuman whole: no neck cut)
    near = np.ones(len(V), bool) if not whole else above_head_cut(V) & (V[:, 1] > MENTON_Y)
    _, dh = closest_on_tris(V, T['V'], T['skin']) if not whole else (None, np.zeros(len(V)))
    if whole: dh[near] = closest_on_tris(V[near], T['V'], T['skin'])[1]
    ear = (dh > EAR_OFF) & (np.abs(V[:, 0]) > 50) & ~below & near
    for _ in range(EAR_GROW): ear[Q[ear[Q].any(1)].ravel()] = True      # (and the root rings round it, which fold where the ear leaves the head)
    drop = below[Q].any(1) | ear[Q].any(1)
    Q = Q[~drop]; Q = Q[main_part(Q)]
    used = np.unique(Q); re = -np.ones(len(V), np.int64); re[used] = np.arange(len(used)); V = V[used]; Q = re[Q]
    Tr = np.zeros((0, 3), np.int64)
    for lp in [l for l in boundary_loops(Q) if abs(V[l].mean(0)[0]) > 50 and abs(V[l].mean(0)[1]) < 60]:      # (the ear holes)
        lo = order_loop(Q, lp); a, b = lo[0], lo[1]
        if ((Q == a) & (np.roll(Q, -1, 1) == b)).any(): lo = lo[::-1]      # (the patch runs each edge the other way round)
        G, q, t = fill_hole(V, lo); V = np.r_[V, G]; Q = np.r_[Q, q]; Tr = np.r_[Tr, t]
    return dict(V=V, Q=Q, Tr=Tr, n_ear=np.int64(ear.sum()), n_below=np.int64(below.sum()))


def order_loop(Q, lp):
    """a boundary loop's vertices in order round it"""
    E = np.r_[Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]]; s = set(lp.tolist())
    key = np.sort(E, 1); ue, c = np.unique(key, axis=0, return_counts=True); b = {tuple(e) for e in ue[c == 1]}
    nb = {}
    for u, v in b:
        if u in s: nb.setdefault(u, []).append(v); nb.setdefault(v, []).append(u)
    out = [lp[0]]; prev = None
    while True:
        nx = [v for v in nb[out[-1]] if v != prev]
        if not nx or nx[0] == out[0]: break
        prev = out[-1]; out.append(nx[0])
    return np.array(out)


def fill_hole(V, loop):
    """close a hole the way a modeller caps one: a ring of quads to an inner loop at half the size, then a fan of
    triangles to the centre (the relax stage then evens the patch out on our skin). Needs a hole that is star-shaped
    round its centre, as an ear's base is."""
    P = V[loop]; c = P.mean(0); m = len(loop); inner = c + 0.5 * (P - c)
    ii = len(V) + np.arange(m); ci = len(V) + m
    Q = np.array([[loop[k], loop[(k + 1) % m], ii[(k + 1) % m], ii[k]] for k in range(m)])
    T = np.array([[ii[k], ii[(k + 1) % m], ci] for k in range(m)])
    return np.r_[inner, c[None]], Q, T


def all_tris(Q, Tr): return np.r_[quads_to_tris(Q), Tr] if len(Tr) else quads_to_tris(Q)


def relax_project(R, T, L, rounds):
    """tangential relaxation then projection, the remeshing loop of Botsch and Kobbelt (2004, "A remeshing approach to
    multiresolution modeling", SGP, section 3): each point moves to the mean of its neighbours within its tangent plane,
    then back onto the target, to the closest point on a skin triangle that faces the same way (normal dot > 0.3), so
    a point near the lid pocket never lands on its inside. The lid and mouth openings stay on their landmark curves."""
    V = R['V'].copy(); Q = R['Q']; Tr = R['Tr']; F = all_tris(Q, Tr); n = len(V)
    E = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), axis=0)
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    Ec = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); ue, c = np.unique(Ec, axis=0, return_counts=True)
    bnd = np.zeros(n, bool); bnd[ue[c == 1].ravel()] = True      # (open edges of quads and patch triangles together)
    TV = T['V']; TF = T['skin']; TN = tri_normals(TV, TF); log = []
    bE = ue[c == 1]      # (each opening by where it is: a lid opening round an eye centre, the mouth slit, else the neck's cut)
    owner = -np.ones(n, np.int64); curves = [L['curve_r'], L['curve_l'], L['curve_mouth']]
    for lp in loops_of_edges(bE): owner[lp] = opening_owner(V, lp)
    lab = R.get('lab'); tucked = np.zeros(n, bool)
    if lab is not None:      # (tucked: the margins are creases inside the mesh, held on their curves; the tuck rows stay put)
        tucked = lab >= TUCK0; owner[(lab >= 1) & (lab < TUCK0)] = lab[(lab >= 1) & (lab < TUCK0)] - 1; owner[tucked] = -1
        bnd = bnd & ~tucked; tucked = tucked | crease_band(F, lab, BAND)      # (the band rides on the subdivision surface)
    neck = owner == 3
    hold = ~above_head_cut(V) if (lab is None and args is not None and args.body) else np.zeros(n, bool)      # (MakeHuman whole: below the head cut it stays as wrapped)
    ring = -np.ones(n, np.int64)
    if lab is None and args.lid_rows and 'ant_r' in L:      # (the cage row next to each lid opening is held on the lid's anterior edge, so the
        for k in (0, 1):                  #  margin's strip is one row of quads and no point is left to pile onto the crease)
            for v in np.where(owner == k)[0]:
                for u in A[v].indices:
                    if owner[u] < 0 and not bnd[u]: ring[u] = k
    Ab = sp.coo_matrix((np.ones(2 * len(bE)), (np.r_[bE[:, 0], bE[:, 1]], np.r_[bE[:, 1], bE[:, 0]])), shape=(n, n)).tocsr(); bdeg = np.maximum(np.asarray(Ab.sum(1)).ravel(), 1)
    for r in range(rounds):
        N = vert_normals(V, F); M = (A @ V) / deg[:, None]; d = M - V; d -= (d * N).sum(1)[:, None] * N
        free = ~bnd & ~tucked & ~((owner >= 0) & (owner < 3)) & ~hold; move = (free | neck) & ~hold; V2 = V.copy(); V2[free] += 0.5 * d[free]
        V2[neck] = 0.5 * V[neck] + 0.5 * ((Ab @ V) / bdeg[:, None])[neck]      # (the neck's cut edge evens out along itself only)
        for k in (0, 1):
            if (ring == k).any(): V2[ring == k] = on_curves(V2[ring == k], [L['ant_r' if k == 0 else 'ant_l']])
        for k in range(3): V2[owner == k] = on_curves(V[owner == k], [curves[k]])      # (held on the curves, not slid along
        #  them: sliding let neighbours pass each other on the lid margin and stretched faces across the opening)
        mv = move & (ring < 0); V2[mv] = closest_facing(V2[mv], N[mv], TV, TF, TN)[0]; dx = np.abs(V2 - V).max(); V = V2      # (only the points that move)
        for side, k in ((1, TUCK0), (-1, TUCK0 + 1)):      # (the lid tucks stay just inside the eyeball's surface, hidden)
            m = lab == k if lab is not None else np.zeros(n, bool); ce = EYE_C * [side, 1, 1]
            if m.any(): u = V[m] - ce; V[m] = ce + (EYE_R - 0.3) * u / np.linalg.norm(u, axis=1)[:, None]
        skinF = F if lab is None else F[(lab[F] < TUCK0).all(1)]
        fl = flipped(V, skinF, T); log.append(dict(round=r, move=float(dx), flipped=int(fl.sum())))
        print('wrap: relax %d move %.3f flipped %d' % (r, dx, fl.sum()), flush=True)
    out = dict(V=V, Q=Q, Tr=Tr, log=np.array(json.dumps(log)))
    if lab is not None: out['lab'] = lab
    return out


def catmull_clark(V, faces, crease=frozenset(), lab=None):
    """one Catmull-Clark step (Catmull and Clark 1978) on quads and triangles, with the boundary rule of DeRose, Kass
    and Truong (1998, "Subdivision surfaces in character animation"): boundary edges split at their midpoints, boundary
    points 6/8 themselves plus 1/8 each boundary neighbour. Returns all-quad faces."""
    nV = len(V); FP = np.array([V[f].mean(0) for f in faces])
    ekey = {}; E = []; Ef = []
    fe = []
    for fi, f in enumerate(faces):
        row = []
        for k in range(len(f)):
            a, b = int(f[k]), int(f[(k + 1) % len(f)]); key = (a, b) if a < b else (b, a)
            if key not in ekey: ekey[key] = len(E); E.append(key); Ef.append([])
            Ef[ekey[key]].append(fi); row.append(ekey[key])
        fe.append(row)
    E = np.array(E); EP = 0.5 * (V[E[:, 0]] + V[E[:, 1]]); bnd_e = np.array([len(x) == 1 or (a, b) in crease for (a, b), x in zip(E.tolist(), Ef)])
    # (a sharp crease is subdivided like a boundary, DeRose et al. 1998, section 3: the lid margin and the lip seam)
    for i in np.where(~bnd_e)[0]: EP[i] = 0.5 * EP[i] + 0.25 * (FP[Ef[i][0]] + FP[Ef[i][1]])
    Fs = np.zeros_like(V); Fc = np.zeros(nV)
    for fi, f in enumerate(faces):
        for v in f: Fs[v] += FP[fi]; Fc[v] += 1
    Rs = np.zeros_like(V); n = np.zeros(nV); mid = 0.5 * (V[E[:, 0]] + V[E[:, 1]])
    np.add.at(Rs, E[:, 0], mid); np.add.at(Rs, E[:, 1], mid); np.add.at(n, E[:, 0], 1); np.add.at(n, E[:, 1], 1)
    nn = np.maximum(n, 1)[:, None]
    NV = (Fs / np.maximum(Fc, 1)[:, None] + 2 * Rs / nn + (n[:, None] - 3) * V) / nn
    nb = np.zeros(nV, np.int64); np.add.at(nb, E[bnd_e].ravel(), 1); bs = np.zeros_like(V)
    np.add.at(bs, E[bnd_e, 0], V[E[bnd_e, 1]]); np.add.at(bs, E[bnd_e, 1], V[E[bnd_e, 0]])
    bv = nb == 2; NV[bv] = 0.75 * V[bv] + 0.125 * bs[bv]; NV[nb > 2] = V[nb > 2]      # (a corner of creases stays put)
    out = np.r_[NV, EP, FP]; eo = nV; fo = nV + len(E); Q = []
    for fi, f in enumerate(faces):
        m = len(f)
        for k in range(m): Q.append([int(f[k]), eo + fe[fi][k], fo + fi, eo + fe[fi][k - 1]])
    Q = np.array(Q, np.int64)
    if lab is None: return out, Q
    # (labels carried down: a crease's edge points keep its label, a point among tuck points is tuck, the rest skin)
    la, lb = lab[E[:, 0]], lab[E[:, 1]]; ce = np.array([(a, b) in crease for a, b in E.tolist()], bool) if len(crease) else np.zeros(len(E), bool)
    el = np.where(ce, np.maximum(la, lb), np.where((la >= TUCK0) | (lb >= TUCK0), np.maximum(la, lb), 0))
    el = np.where(ce, np.where(la < TUCK0, la, lb), el)
    fl = np.array([max([x for x in lab[f] if x >= TUCK0], default=0) for f in faces], np.int64)
    nc = set()
    for i, (a, b) in enumerate(E.tolist()):
        if ce[i]: e1 = (min(a, eo + i), max(a, eo + i)); e2 = (min(b, eo + i), max(b, eo + i)); nc.add(e1); nc.add(e2)
    return out, Q, np.r_[lab, el, fl], frozenset(nc)


def opening_owner(V, lp):
    m = V[lp].mean(0)
    return 0 if np.linalg.norm(m - EYE_C) < 15 else 1 if np.linalg.norm(m - EYE_C * [-1, 1, 1]) < 15 else 2 if (abs(m[0]) < 8 and -70 < m[1] < -25 and m[2] > 60) else 3


ZIP = 2.0          # mm in from each mouth corner over which the slit's upper and lower points are joined: the lips
#                    meet at the commissure, so the opening ends there in a point of joined skin, not in MakeHuman's fan
#                    of edges (rejection 695: spikes at both corners). EXPERIMENTAL, judged by the flip count and clay


def zip_corners(R, L):
    """join the mouth slit's upper and lower points pair by pair from each corner inward, over the last ZIP mm"""
    V = R['V'].copy(); faces = [list(q) for q in R['Q']] + [list(t) for t in R['Tr']]; F = all_tris(R['Q'], R['Tr'])
    Ec = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); ue, c = np.unique(Ec, axis=0, return_counts=True); bE = ue[c == 1]
    lp = [l for l in loops_of_edges(bE) if opening_owner(V, l) == 2][0]
    nb = {}
    for a, b in bE[np.isin(bE[:, 0], lp) & np.isin(bE[:, 1], lp)]: nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
    corner = float(L['corner']); merge = {}
    for side in (1, -1):
        c0 = lp[np.argmax(side * V[lp, 0])]; a, b = nb[c0]; pa = pb = c0
        while side * V[a, 0] > corner - ZIP and side * V[b, 0] > corner - ZIP and a != b:
            merge[b] = a; V[a] = 0.5 * (V[a] + V[b])
            na = [x for x in nb[a] if x != pa][0]; nbb = [x for x in nb[b] if x != pb][0]; pa, pb, a, b = a, b, na, nbb
    out_q = []; out_t = []
    for f in faces:
        g = [merge.get(v, v) for v in f]; u = [v for i, v in enumerate(g) if v != g[i - 1]]
        if len(u) == 4: out_q.append(u)
        elif len(u) == 3: out_t.append(u)
    V[list(merge.values())] = on_curves(V[list(merge.values())], [L['curve_mouth']]) if merge else V[list(merge.values())]
    used = np.unique(np.r_[np.array(out_q).ravel(), np.array(out_t, np.int64).ravel()]); re = -np.ones(len(V), np.int64); re[used] = np.arange(len(used))
    return dict(V=V[used], Q=re[np.array(out_q)], Tr=re[np.array(out_t, np.int64).reshape(-1, 3)], zipped=np.int64(len(merge)))


def tuck(R, T, L):
    """carry each lid opening and the mouth slit on past its crease, so the crease falls between two rows of the mesh
    instead of on its open edge (the last row folded over the crease in the first wrap, 1.2% of faces). Each opening's
    edge loop becomes a sharp crease (lid margin, lip seam) and a new row of quads runs from it: round the eyeball and
    behind it at the lids, straight back into the head at the mouth, the upper lip's row above the lower's."""
    V = R['V'].copy(); faces = [list(q) for q in R['Q']] + [list(t) for t in R['Tr']]; F = all_tris(R['Q'], R['Tr'])
    Ec = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); ue, c = np.unique(Ec, axis=0, return_counts=True); bE = ue[c == 1]
    directed = set()
    for f in faces:
        for k in range(len(f)): directed.add((f[k], f[(k + 1) % len(f)]))
    lab = np.zeros(len(V), np.int64); crease = set(); newV = []; newF = []
    for lp in loops_of_edges(bE):
        k = opening_owner(V, lp)
        if k == 3: continue
        sub = bE[np.isin(bE[:, 0], lp) & np.isin(bE[:, 1], lp)]; nb = {}
        for a, b in sub: nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
        order = [lp[0]]; prev = None
        while True:
            nx = [v for v in nb[order[-1]] if v != prev]
            if not nx or nx[0] == order[0]: break
            prev = order[-1]; order.append(nx[0])
        order = np.array(order)
        if (order[0], order[1]) in directed: order = order[::-1]      # (the new row runs each edge the other way round)
        lab[order] = k + 1; m = len(order); base = len(V) + len(newV)
        for v in order:
            p = V[v]
            if k < 2:
                ce = EYE_C * [1 if k == 0 else -1, 1, 1]; u = (p - ce) / np.linalg.norm(p - ce)
                ax = np.cross([0, 0, 1.0], u); ax /= max(np.linalg.norm(ax), 1e-9); a = TUCK_LID / EYE_R
                u2 = u * np.cos(a) + np.cross(ax, u) * np.sin(a) + ax * (ax @ u) * (1 - np.cos(a))      # (Rodrigues: away from the pupil)
                newV.append(ce + (EYE_R - 0.3) * u2)
            else:
                fc = np.mean([V[f].mean(0) for f in faces if v in f], 0); up = 1.0 if fc[1] > p[1] else -1.0
                newV.append(p + [0, 0.1 * up, -TUCK_LIP])
        for i in range(m):
            a, b = order[i], order[(i + 1) % m]; crease.add((min(a, b), max(a, b)))
            newF.append([a, b, base + (i + 1) % m, base + i])
        lab = np.r_[lab, np.full(m, TUCK0 + k)]
    V = np.r_[V, np.array(newV)]; Q = np.r_[R['Q'], np.array(newF, np.int64)]
    return dict(V=V, Q=Q, Tr=R['Tr'], lab=lab, crease=np.array(sorted(crease), np.int64))


BAND = 4           # rings of the subdivided mesh on each crease's skin side left on the subdivision surface, not
#                    projected: projection by closest point piles points onto the crease line (226 triangles under 0.001
#                    mm2 in the first blend-shape test). At two Catmull-Clark levels 4 rings span one cage row. EXPERIMENTAL


def crease_band(F, lab, k):
    """skin points within k edge rings of a crease point"""
    n = len(lab); E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    m = (lab >= 1) & (lab < TUCK0); b = m.copy()
    for _ in range(k): b = b | (A @ b.astype(float) > 0)
    return b & (lab == 0)


STRIP_ROWS = 4     # rows from a crease to the cage row next to it after two Catmull-Clark levels (each cage edge in 4)


def even_strip(R, T):
    """space the rows evenly between each crease (lid margin, lip seam) and the cage row next to it: each point k rows
    out goes k/4 of the way from its crease point to its point on the fourth row, along the spoke of edges that joins
    them, then onto our skin. The subdivision left these rows bunched against the crease, as slivers 70 times smaller
    than the mesh's median triangle that the eye sliders could not move without breaking."""
    V = R['V'].copy(); Q = R['Q']; lab = R['lab']; n = len(V); F = quads_to_tris(Q)
    E = np.unique(np.sort(np.r_[Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]], 1), axis=0)
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    row = np.full(n, -1); row[(lab >= 1) & (lab < TUCK0)] = 0; skin = lab == 0
    for r in range(1, STRIP_ROWS + 1):
        nb = (A @ (row == r - 1).astype(float)) > 0; row[nb & skin & (row < 0)] = r
    down = np.full(n, -1); up = np.full(n, -1)
    for v in np.where((row >= 1) & (row <= STRIP_ROWS))[0]:
        nb = A[v].indices; lo = nb[row[nb] == row[v] - 1]; hi = nb[row[nb] == row[v] + 1]
        if len(lo): down[v] = lo[np.argmin(np.linalg.norm(V[lo] - V[v], axis=1))]
        if len(hi): up[v] = hi[np.argmin(np.linalg.norm(V[hi] - V[v], axis=1))]
    moved = 0; TN = tri_normals(T['V'], T['skin']); N = vert_normals(V, F); P = V.copy()
    for v in np.where((row >= 1) & (row < STRIP_ROWS))[0]:
        a = v; ka = 0
        while row[a] > 0 and down[a] >= 0: a = down[a]; ka += 1
        b = v; kb = 0
        while row[b] < STRIP_ROWS and up[b] >= 0: b = up[b]; kb += 1
        if row[a] != 0 or row[b] != STRIP_ROWS: continue
        t = ka / float(ka + kb); P[v] = (1 - t) * V[a] + t * V[b]; moved += 1
    m = (row >= 1) & (row < STRIP_ROWS)
    if m.any(): Pp, _ = closest_facing(P[m], N[m], T['V'], T['skin'], TN); V[m] = Pp
    out = dict(R); out['V'] = V; out['strip_moved'] = np.int64(moved); return out


MERGE = 0.05       # mm: points closer than this are one point, as Blender's Merge by Distance does (its default is
#                    0.1 mm). They are the points the projection piled onto the lid and lip creases (226 triangles under
#                    0.001 mm2), which no slider can move apart without turning a triangle over


def merge_close(R):
    """merge points joined by an edge shorter than MERGE (keeping the lower label, so a crease point wins), then drop
    faces left with under three points; a quad that loses a corner becomes a triangle"""
    V = R['V'].copy(); Q = R['Q']; lab = R['lab'].copy(); n = len(V)
    E = np.unique(np.sort(np.r_[Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]], 1), axis=0)
    short = E[np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1) < MERGE]
    par = np.arange(n)
    def root(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for a, b in short:
        ra, rb = root(a), root(b)
        if ra == rb: continue
        keep, drop = (ra, rb) if (lab[ra] > 0, lab[ra]) >= (lab[rb] > 0, lab[rb]) else (rb, ra)      # (a labelled point stays)
        par[drop] = keep
    r = np.array([root(i) for i in range(n)]); quads = []; tris = []
    for q in Q:
        g = [r[v] for v in q]; u = [v for i, v in enumerate(g) if v != g[i - 1]]
        u = [v for i, v in enumerate(u) if v not in u[:i]]
        if len(u) == 4: quads.append(u)
        elif len(u) == 3: tris.append(u)
    used = np.unique(np.r_[np.ravel(quads), np.ravel(tris)].astype(np.int64)); re = -np.ones(n, np.int64); re[used] = np.arange(len(used))
    return dict(V=V[used], Q=re[np.array(quads, np.int64)], Tr=re[np.array(tris, np.int64).reshape(-1, 3)], lab=lab[used], merged=np.int64(n - len(used)))


def untangle(R, T, rounds=15):
    """local untangling of the hooks the projection leaves within a millimetre of the lid margins and the lip seam:
    each free point of a face turned against our skin moves to the plain mean of its neighbours (the Laplacian fix for
    inverted elements, as in mesh untangling, Knupp 2001, "Hexahedral and tetrahedral mesh untangling") and back onto
    the skin by closest point; nothing else moves. Creases, tucks and the neck edge stay."""
    V = R['V'].copy(); Q = R['Q']; lab = R['lab']; F = quads_to_tris(Q); n = len(V)
    E = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), axis=0)
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr(); deg = np.asarray(A.sum(1)).ravel()
    Ec = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); ue, c = np.unique(Ec, axis=0, return_counts=True); bnd = np.zeros(n, bool); bnd[ue[c == 1].ravel()] = True
    skinF = (lab[F] < TUCK0).all(1); Fs = F[skinF]; log = []; band = crease_band(F, lab, BAND)
    for r in range(rounds):
        fl = flipped(V, Fs, T); log.append(int(fl.sum()))
        if not fl.any(): break
        m = np.zeros(n, bool); m[Fs[fl].ravel()] = True; m &= (lab == 0) & ~bnd & ~band
        M = (A @ V) / deg[:, None]; P = M[m]; V[m] = closest_on_tris(P, T['V'], T['skin'])[0]
    log.append(int(flipped(V, Fs, T).sum())); print('wrap: untangle flipped by round', log, flush=True)
    return dict(V=V, Q=Q, Tr=R['Tr'], lab=lab, log=np.array(log))


def subdivide_project(R, T, L, levels, rounds, mode):
    """the cage subdivided (Catmull-Clark) and laid on our skin, then relaxed there: the mesh the game and the creator
    use. Openings (lids, mouth, neck) stay boundaries."""
    V = R['V']; faces = [list(q) for q in R['Q']] + [list(t) for t in R['Tr']]
    lab = R.get('lab'); crease = frozenset(map(tuple, R['crease'].tolist())) if 'crease' in R else frozenset()
    for _ in range(levels):
        if lab is None: V, Q = catmull_clark(V, faces)
        else: V, Q, lab, crease = catmull_clark(V, faces, crease, lab)
        faces = [list(q) for q in Q]
    if mode == 'relax':
        D = dict(V=V, Q=Q, Tr=np.zeros((0, 3), np.int64))
        if lab is not None: D['lab'] = lab
        return relax_project(D, T, L, rounds)
    F = quads_to_tris(Q); N = vert_normals(V, F); P, hit = ray_project(V, N, T['V'], T['skin'])
    miss = ~hit; P[miss] = closest_on_tris(V[miss], T['V'], T['skin'])[0] if miss.any() else P[miss]
    print('wrap: subdivided points laid along their normals %d, by closest point %d' % (hit.sum(), miss.sum()), flush=True)
    return dict(V=P, Q=Q, Tr=np.zeros((0, 3), np.int64), n_ray=np.int64(hit.sum()))


def loops_of_edges(bE):
    """the connected chains of a set of edges, as arrays of their points"""
    nb = {}
    for u, v in bE: nb.setdefault(u, []).append(v); nb.setdefault(v, []).append(u)
    seen = set(); out = []
    for s0 in nb:
        if s0 in seen: continue
        comp = []; st = [s0]
        while st:
            u = st.pop()
            if u in seen: continue
            seen.add(u); comp.append(u); st.extend(nb[u])
        out.append(np.array(comp))
    return out


def on_curves(P, curves):
    """each point to the closest point on the closest of the polylines"""
    best = np.full(len(P), np.inf); out = P.copy()
    for Cv in curves:
        a = Cv[:-1]; b = Cv[1:]; ab = b - a; L2 = np.maximum((ab * ab).sum(1), 1e-12)
        t = np.clip(((P[:, None] - a[None]) * ab[None]).sum(2) / L2[None], 0, 1); X = a[None] + t[..., None] * ab[None]
        d = np.linalg.norm(X - P[:, None], axis=2); i = d.argmin(1); dm = d[np.arange(len(P)), i]; m = dm < best
        out[m] = X[np.arange(len(P)), i][m]; best[m] = dm[m]
    return out


def ray_project(P, N, V, F, maxd=3.0, k=48):
    """each point moved along its own normal (either way) to the nearest crossing with the triangles within reach
    (Moller and Trumbore 1997): the projection a shrink-wrap along normals makes. Unlike the closest point it keeps
    neighbours in order inside a concave crease such as the lid margin, where many closest points pile onto the crease
    line. Points with no crossing within maxd keep their place."""
    C = V[F].mean(1); tree = cKDTree(C); out = P.copy(); hit = np.zeros(len(P), bool)
    A0 = V[F[:, 0]]; E1 = V[F[:, 1]] - A0; E2 = V[F[:, 2]] - A0
    _, nn = tree.query(P, k=k)
    for q in range(len(P)):
        ts = nn[q]; o = P[q]; r = N[q]; e1 = E1[ts]; e2 = E2[ts]; a = A0[ts]
        p = np.cross(r, e2); det = (e1 * p).sum(1); ok = np.abs(det) > 1e-12; inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        tv = o - a; u = (tv * p).sum(1) * inv; qv = np.cross(tv, e1); v = (qv * r).sum(1) * inv; t = (e2 * qv).sum(1) * inv
        m = ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (np.abs(t) < maxd)
        if m.any(): tt = t[m][np.argmin(np.abs(t[m]))]; out[q] = o + tt * r; hit[q] = True
    return out, hit


def closest_facing(P, N, V, F, FN, k=16):
    """closest point on a triangle whose normal agrees with the query normal (dot > 0.3)"""
    inc = [[] for _ in range(len(V))]
    for t, f in enumerate(F):
        for v in f: inc[v].append(t)
    on = np.array([len(x) > 0 for x in inc]); idx = np.where(on)[0]
    _, nn = cKDTree(V[idx]).query(P, k=k); nn = idx[nn]; out = P.copy(); dist = np.full(len(P), np.inf)
    for q in range(len(P)):
        ts = np.unique(np.concatenate([inc[v] for v in nn[q]]).astype(np.int64))
        if len(ts) == 0: continue
        ts = ts[(FN[ts] @ N[q]) > 0.3]
        if len(ts) == 0: continue
        X = cp_tri(P[q], V[F[ts, 0]], V[F[ts, 1]], V[F[ts, 2]]); d = np.linalg.norm(X - P[q], axis=1); i = d.argmin()
        out[q] = X[i]; dist[q] = d[i]
    return out, dist


def flipped(V, F, T):
    """triangles that face against the skin triangle closest to their centre (head skin only: the ear shells' backs and
    the neck cap are not skin the new mesh lies on)"""
    C = V[F].mean(1); _, _, t = closest_on_tris(C, T['V'], T['skin'], with_tri=True)
    return (tri_normals(V, F) * tri_normals(T['V'], T['skin'][t])).sum(1) < 0


def quality(V, Q, Tr):
    a = V[Q]; F_ = all_tris(Q, Tr)
    def ang(p, q, r):
        u = p - q; v = r - q; return np.degrees(np.arccos(np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-12), -1, 1)))
    qa = np.stack([ang(a[:, (k - 1) % 4], a[:, k], a[:, (k + 1) % 4]) for k in range(4)], 1)
    return dict(quad_min_angle_p1=float(np.percentile(qa.min(1), 1)), quad_max_angle_p99=float(np.percentile(qa.max(1), 99)),
                quads_under_20deg=int((qa.min(1) < 20).sum()), quads_over_160deg=int((qa.max(1) > 160).sum()),
                tris_under_0p001mm2=int((0.5 * np.linalg.norm(np.cross(V[F_[:, 1]] - V[F_[:, 0]], V[F_[:, 2]] - V[F_[:, 0]]), axis=1) < 1e-3).sum()))


def summary(R, T, L, s):
    """the mesh's gauges: distance of its skin points to our skin, faces turned against our skin, folded edges
    (neighbouring faces over 120 degrees apart), quad angles. The tuck rows (behind the eyeball, inside the closed
    lips) are hidden and lie off our skin by design: they count only for folds."""
    V = R['V']; Q = R['Q']; Tr = R['Tr']; F = all_tris(Q, Tr); lab = R.get('lab')
    skinV = (np.ones(len(V), bool) if not (args is not None and args.body) else above_head_cut(V)) if lab is None else lab < TUCK0; skinF = (skinV[F]).all(1)
    _, d = closest_on_tris(V[skinV], T['V'], T['skin_all'])
    n = tri_normals(V, F); E = {}; fold = np.zeros(len(F), bool)
    for t, f in enumerate(F):
        for k in range(3):
            e = (min(f[k], f[(k + 1) % 3]), max(f[k], f[(k + 1) % 3]))
            if e in E:
                if (n[E[e]] * n[t]).sum() < -0.5: fold[E[e]] = fold[t] = True
            else: E[e] = t
    Fb = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); ue, c = np.unique(Fb, axis=0, return_counts=True)
    return dict(points=int(len(V)), quads=int(len(Q)), tris=int(len(Tr)), landmarks=int(len(L['i'])), scale=float(s),
                dist_p95=float(np.percentile(d, 95)), dist_max=float(d.max()), flipped=int(flipped(V, F[skinF], T).sum()),
                folded_skin=int((fold & skinF).sum()), folded_tuck=int((fold & ~skinF).sum()), open_loops=[int(len(l)) for l in loops_of_edges(ue[c == 1])],
                **quality(V, Q, Tr))


def main():
    S = staged('source', skey(file_key(args.mh), (1e5 if args.body else args.neck_cut), code_key('load_mh', 'face_flood', 'occlusion', 'main_part'), LID_RIM), lambda: load_mh(args.mh, 1e5 if args.body else args.neck_cut))
    T = staged('target', skey(file_key(args.skin), args.n_head, code_key('load_target')), lambda: load_target(args.skin, args.n_head))
    kL = skey(REPORT['stages']['source']['key'], REPORT['stages']['target']['key'], code_key('landmarks', 'boundary_loops', 'lip_seam', 'mean_curvature', 'margin_points', 'ell_angle', 'ell_rad', 'lid_margin', 'lid_anterior'), LID_STRIP)
    L = staged('landmarks', kL, lambda: landmarks(S, T))
    s, R, t = similarity(S['V'][L['i']], L['P'])
    S2 = dict(S); S2['V'] = s * S['V'] @ R + t; S2['eyes'] = s * S['eyes'] @ R + t
    kN = skey(kL, args.alphas, code_key('nicp', 'vert_normals', 'quads_to_tris', 'similarity'))
    BT = None
    if args.body:
        to_body, to_ours = body_frame(args.b2page, args.fit)
        BT = body_targets(args.mh, S['V'], args.body, to_ours); print('wrap: body held on its fit at %d points' % len(BT['i']), flush=True)
        kN = skey(kN, file_key(args.body), file_key(args.fit), file_key(args.b2page), NECK_BASE_Y, HEAD_CUT_BACK, HEAD_CUT_FRONT, PAGE_HH, code_key('body_frame', 'body_targets', 'above_head_cut'))
    W = staged('nicp', kN, lambda: nicp(S2, T, L, [float(a) for a in args.alphas.split(',')], BT))
    kT = skey(kN, code_key('trim', 'order_loop', 'fill_hole', 'closest_on_tris', 'cp_tri', 'main_part'), EAR_OFF, EAR_GROW)
    Rm = staged('trim', kT, lambda: trim(W, T, L))
    Rx = staged('relax', skey(kT, args.relax, args.lid_rows, code_key('relax_project', 'closest_facing', 'flipped', 'all_tris', 'on_curves', 'loops_of_edges', 'opening_owner', 'crease_band')), lambda: relax_project(Rm, T, L, args.relax))
    Zp = staged('zip', skey(REPORT['stages']['relax']['key'], ZIP, code_key('zip_corners', 'opening_owner', 'loops_of_edges', 'on_curves')), lambda: zip_corners(Rx, L))
    Tk = staged('tuck', skey(REPORT['stages']['zip']['key'], TUCK_LID, TUCK_LIP, code_key('tuck', 'opening_owner', 'loops_of_edges')), lambda: tuck(Zp, T, L))
    if args.body: Tk = dict(Tk); Tk['lab'] = np.where((Tk['lab'] == 0) & ~above_head_cut(Tk['V']), BODY, Tk['lab'])      # (skull base, neck, body)
    Sd = staged('subdivide', skey(REPORT['stages']['tuck']['key'], args.levels, args.sub_mode, args.sub_relax, BAND, code_key('crease_band', 'subdivide_project', 'catmull_clark', 'ray_project', 'closest_on_tris', 'relax_project', 'closest_facing', 'on_curves', 'loops_of_edges', 'opening_owner', 'flipped')), lambda: subdivide_project(Tk, T, L, args.levels, args.sub_relax, args.sub_mode))
    Sd = staged('untangle', skey(REPORT['stages']['subdivide']['key'], code_key('untangle', 'flipped', 'crease_band'), BAND), lambda: untangle(Sd, T))
    kU = REPORT['stages']['untangle']['key']
    if args.lid_rows:      # EXPERIMENTAL (o28): no gain on the eye sliders, kept off by default
        Sd = staged('strip', skey(kU, STRIP_ROWS, code_key('even_strip', 'closest_facing')), lambda: even_strip(Sd, T))
        print('wrap: strip rows re-spaced at %d points' % int(Sd['strip_moved']), flush=True); kU = REPORT['stages']['strip']['key']
    Sd = staged('merge', skey(kU, MERGE, code_key('merge_close')), lambda: merge_close(Sd))
    print('wrap: merged %d points' % int(Sd['merged']), flush=True)
    REPORT['cage'] = summary(Rx, T, L, s); REPORT['wrap'] = summary(Sd, T, L, s); REPORT['tucked_cage'] = summary(Tk, T, L, s)
    V = Rx['V']; Q = Rx['Q']; Tr = Rx['Tr']
    np.savez_compressed(os.path.join(args.out, 'wrapped.npz'), V=V, Q=Q, Tr=Tr); np.savez_compressed(os.path.join(args.out, 'subdivided.npz'), V=Sd['V'], Q=Sd['Q'], Tr=Sd.get('Tr', np.zeros((0, 3), np.int64)), lab=Sd.get('lab', np.zeros(len(Sd['V']), np.int64)))
    if args.body:      # (the same mesh in the mannequin's body frame, mm, z up, facing -y)
        np.savez_compressed(os.path.join(args.out, 'subdivided_bodyframe.npz'), V=to_body(Sd['V']), Q=Sd['Q'], Tr=Sd.get('Tr', np.zeros((0, 3), np.int64)), lab=Sd['lab'])
    json.dump(REPORT, open(os.path.join(args.out, 'report.json'), 'w'), indent=1); print('wrap: cage', json.dumps(REPORT['cage']), '\nwrap: subdivided', json.dumps(REPORT['wrap']), flush=True)


if __name__ == '__main__': main()
