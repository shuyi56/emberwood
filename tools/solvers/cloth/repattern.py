"""Quick repattern of the riding habit's bodice (John, 2026-12-19: "Do a quick repattern of the riding habit";
"Understand the forces and material"). EXPERIMENTAL.

The bodice is cut the period way instead of cast as one shell (docs: the bodice diagnosis): the corseted torso, let
out by the shared ease spec and the layers under it, is cut into the 1880s pieces (front with two darts, side body,
back) and each piece is flattened (ARAP, Liu et al. 2008, from blender/tension/tension.py). The flattening is the
pattern. What is read off it:

  darts        each dart's intake at the waist and its angle at the tip, from how far its two legs open in the flat
  seam pairs   for every seam, the length of each of its two edges in the flat, and the difference (the triangle
               filter: a difference past the cloth's ease shows as a dart, dog-ear or pucker)
  grain modes  the strain the body still asks of each flat piece, split in the piece's grain frame into warp, weft
               and shear (bias). Woven wool barely stretches on the grain and gives in shear, so demand in the stiff
               modes has to be cut out, demand in shear can be shrunk or stretched in with the iron
  forces       where the cloth is pulled longer than it is cut (tension: it presses on the body, harder where the
               body is more curved) and where it has more cloth than room (compression: it wrinkles unless shrunk)

No Blender: the body is the mannequin's own mesh (/mnt/project-files/mannequin/body-mesh.npz, metres), measured by
rays from the trunk's axis, drawn in by the corset with blender/shared/habit.py's own numbers. Stages are cached in
OUT/cache keyed on their inputs and the code.

    python3 tools/solvers/cloth/repattern.py OUT [--quick]
"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'blender', 'shared'))
sys.path.insert(0, os.path.join(ROOT, 'blender', 'tension'))
import habit  # noqa: E402
import tension  # noqa: E402

MESH = '/mnt/project-files/mannequin/body-mesh.npz'
SPEC = os.path.join(ROOT, 'blender', 'shared', 'riding_habit.json')
H = 9.394871472794819 * 0.02365512084370093      # the head's height in metres (mannequin/fit.json: body_head.H x mm_per_unit)
W_NECK = 0.043                                    # the neck's half-width in metres (measured: slices z -0.04..0.00)

# --- the cut: an 1880s habit bodice (darts and seams after redingote/bodice.py's placement; the sources there)
CUT = dict(
    dart_tip_below_apex=(0.030, 0.055),   # each dart's tip below the bust apex (m): the first ends 2.5-3 cm under it
    dart_theta=(0.0, 0.30),               # out from the apex's angle (rad), at the waist the first is under the apex
    dart_foot=(0.06, 0.045),              # below the waist (m): the darts run into the basque and stop
    underarm=1.62,                        # the underarm seam's angle (rad from the front)
    side_back=(2.05, 2.62, 2.50),         # the side-back seam: at the armhole's back, at the waist, at the hem
    hem=(1.55, 0.70, 1.80),               # the basque's depth below the waist in neck half-widths: front point, hips, back
    scye_drop=0.35,                       # the armhole's bottom below the armpit, in neck half-widths
)


# ------------------------------------------------------------------ caching (key on inputs and code)
def _key(*parts):
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(p.tobytes())
        else:
            h.update(repr(p).encode())
    return h.hexdigest()[:16]


def _code(*fns):
    import inspect
    return _key(*[inspect.getsource(f) for f in fns])


def cached(out, name, key, fn):
    path = os.path.join(out, 'cache', '%s-%s.npz' % (name, key))
    if os.path.exists(path):
        d = np.load(path, allow_pickle=True)
        return {k: d[k] for k in d.files}, 0.0, True
    t = time.time()
    r = fn()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **r)
    return r, time.time() - t, False


# ------------------------------------------------------------------ stage 1: the trunk measured, then corseted
def measure_trunk(V, F):
    zs = np.arange(-0.62, -0.05, 0.005)
    th = np.arange(habit.N_THETA) * (2 * math.pi / habit.N_THETA)
    tz = V[F][:, :, 2]
    zmin, zmax = tz.min(1), tz.max(1)
    # the axis: the middle front to back between ribs and hips
    mids = []
    for z in np.arange(-0.40, -0.30, 0.005):
        s = V[(np.abs(V[:, 2] - z) < 0.003) & (np.abs(V[:, 0]) < 0.01)]
        if len(s):
            mids.append(0.5 * (s[:, 1].min() + s[:, 1].max()))
    cy = float(np.median(mids))
    R = np.zeros((len(zs), len(th)))
    dirs = np.stack([-np.sin(th), -np.cos(th)], 1)
    for i, z in enumerate(zs):
        tri = F[(zmin <= z) & (zmax > z)]
        P = V[tri]
        segs = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            pa, pb = P[:, a], P[:, b]
            cross = (pa[:, 2] - z) * (pb[:, 2] - z) <= 0
            t = (z - pa[:, 2]) / np.where(np.abs(pb[:, 2] - pa[:, 2]) < 1e-12, 1e-12, pb[:, 2] - pa[:, 2])
            q = pa + (pb - pa) * t[:, None]
            segs.append((cross, q[:, :2]))
        # two crossing edges per triangle
        pts = np.full((len(P), 2, 2), np.nan)
        cnt = np.zeros(len(P), int)
        for cross, q in segs:
            k = cross & (cnt < 2)
            pts[k, cnt[k]] = q[k]
            cnt[k] += 1
        ok = cnt == 2
        A = pts[ok, 0] - np.array([0.0, cy])
        B = pts[ok, 1] - np.array([0.0, cy])
        # ray o + t d against segment A + s (B - A)
        E = B - A
        den = dirs[:, None, 0] * E[None, :, 1] - dirs[:, None, 1] * E[None, :, 0]
        den = np.where(np.abs(den) < 1e-15, 1e-15, den)
        t = (A[None, :, 0] * E[None, :, 1] - A[None, :, 1] * E[None, :, 0]) / den
        s = (A[None, :, 0] * dirs[:, None, 1] - A[None, :, 1] * dirs[:, None, 0]) / den
        hit = (s >= 0) & (s <= 1) & (t > 0.01)
        tt = np.where(hit, t, np.inf).min(1)
        R[i] = np.where(np.isfinite(tt), tt, R[i - 1] if i else 0.1)
    R = habit._smooth(R)
    g = np.array([habit._girth(R[i], th) for i in range(len(zs))])
    sel = (zs > -0.42) & (zs < -0.28)
    zw = float(zs[sel][np.argmin(g[sel])])
    return dict(zs=zs, R=R, cy=np.float64(cy), z_waist=np.float64(zw), girth=g)


def corset(m):
    M = habit.Measure(H, float(m['cy']), m['zs'], m['R'], float(m['z_waist']))
    return M, M.table()


# ------------------------------------------------------------------ stage 2: the shell to be cut
def spec_ease():
    s = json.load(open(SPEC))
    b = s['derived']['layers']['bodice']
    return {k: v['ease_over_beneath_cm'] / (2 * math.pi) / 100.0 for k, v in b.items()}, s['fabrics']


def vertex_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], n)
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]


def landmarks(V, M, zw, cy):
    w = W_NECK
    # bust apex: the furthest-forward point of the front between under-bust and armpit
    band = (V[:, 2] > zw + 0.08) & (V[:, 2] < zw + 0.20) & (V[:, 0] < -0.02) & (V[:, 0] > -0.12)
    ap = V[band][np.argmin(V[band][:, 1])]
    # the armpit: the lowest height at which the arm's skin meets the trunk (the gap beside the trunk closes)
    z_pit = None
    for z in np.arange(zw, zw + 0.25, 0.002):
        s = V[(np.abs(V[:, 2] - z) < 0.002) & (V[:, 0] < 0)]
        xs = np.sort(-s[:, 0])
        gaps = np.diff(xs)
        if len(gaps) and gaps.max() < 0.006:
            z_pit = float(z)
            break
    top = V[(V[:, 0] < 0) & (V[:, 2] > z_pit)]
    k = np.argmin(top[:, 0])
    sp = top[k]                                   # the shoulder point: the outermost point above the armpit
    return dict(apex=ap, z_pit=z_pit, shoulder=sp, w=w)


def build_shell(V, F, m, ease, fabrics):
    """The bodice's shell on a grid of the corseted trunk's sections (rows of height, columns of angle from the front
    round her right side to the back's middle), so the arm, which joins the trunk above the armpit, never enters the
    cloth: the armhole is cut out of the grid where the arm is."""
    M, CR = corset(m)
    zs, R = m['zs'], m['R']
    zw, cy = float(m['z_waist']), float(m['cy'])
    L = landmarks(V, M, zw, cy)
    w = L['w']
    z_pit, sp = L['z_pit'], L['shoulder']
    z_bot = z_pit - CUT['scye_drop'] * w
    n = habit.N_THETA
    cols = np.arange(n // 2 + 1)                      # 0 (the front's middle) to n/2 (the back's middle)
    th = cols * (2 * math.pi / n)
    rows = np.nonzero(zs >= zw - CUT['hem'][2] * w - 0.012)[0]
    z = zs[rows]
    Rc = CR[rows][:, cols]
    G = np.stack([-Rc * np.sin(th)[None], cy - Rc * np.cos(th)[None], np.repeat(z[:, None], len(cols), 1)], 2)
    nr, nc = G.shape[:2]
    idx = np.arange(nr * nc).reshape(nr, nc)
    T = np.concatenate([np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:]], 2).reshape(-1, 3),
                        np.stack([idx[:-1, :-1], idx[1:, 1:], idx[1:, :-1]], 2).reshape(-1, 3)])
    X = G.reshape(-1, 3).copy()
    # let out: what is worn under it (chemise everywhere, the corset between its edges) and the spec's ease
    thx = np.tile(th, nr)
    t_lin = fabrics['linen']['thick_u'] * 0.02619
    t_cor = habit.CORSET_THICK * H
    on_corset = (X[:, 2] < M.top(thx)) & (X[:, 2] > M.bottom(thx))
    z_b = L['apex'][2]
    zz = np.array([zw - 0.75 * H, zw - 0.33 * H, zw, zw + 0.5 * (z_b - zw), z_b, sp[2]])
    ee = np.array([ease['hip'], ease['high_hip'], ease['waist'], ease['under_bust'], ease['bust'], ease['neck_base']])
    e = np.interp(X[:, 2], zz, ee)
    back = np.clip(-np.cos(thx) / 0.5, 0, 1) * np.clip((X[:, 2] - z_b + 0.04) / 0.06, 0, 1)
    e = e + back * (ease['across_back'] - e)
    N = vertex_normals(X, T)
    N *= np.sign((N[:, :2] * (X[:, :2] - [0, cy])).sum(1))[:, None]     # (outward)
    X = X + N * (t_lin + t_cor * on_corset + e)[:, None]
    # the cuts made on the grid: the armhole (the arm's join, seen from the side an ellipse from the shoulder point
    # down to the armhole's bottom), past the shoulder point, and the neck (where the section closes in on the neck)
    ay, az = 0.055, 0.5 * (sp[2] - z_bot)
    yc, zc = cy + 0.006, 0.5 * (sp[2] + z_bot)
    r_side = float(habit._bilerp(zs, CR, z_bot, math.pi / 2))
    x_in = r_side - 0.012
    inside = (((X[:, 1] - yc) / ay) ** 2 + ((X[:, 2] - zc) / az) ** 2 < 1.0) & (-X[:, 0] > x_in)
    beyond = (-X[:, 0] > 0.97 * abs(sp[0])) & (X[:, 2] > z_bot)
    r_neck = habit._bilerp(zs, R, zs[-1] - 0.01, thx)
    rad = np.hypot(X[:, 0], X[:, 1] - cy)
    neck = (X[:, 2] > sp[2]) & (rad < (1.08 + 0.17 * np.clip(np.cos(thx), 0, 1)) * r_neck + 0.008)
    keepv = ~(inside | beyond | neck)
    T = T[keepv[T].all(1)]
    T = _component(T, len(X), int(idx[np.argmin(np.abs(z - zw)), 0]))
    used = np.unique(T)
    remap = -np.ones(len(X), int)
    remap[used] = np.arange(len(used))
    return dict(X=X[used], T=remap[T], apex=L['apex'], z_pit=np.float64(z_pit), z_bot=np.float64(z_bot), shoulder=sp,
                z_waist=np.float64(zw), cy=np.float64(cy), w=np.float64(w), ease_z=zz, ease_v=ee)


def _component(tri, n, seed):
    import scipy.sparse as sp
    import scipy.sparse.csgraph as cg
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, lab = cg.connected_components(A, directed=False)
    return tri[lab[tri[:, 0]] == lab[seed]]


# ------------------------------------------------------------------ stage 3: cut into pieces, flatten
PIECES = ['front', 'side body', 'back']


def labels(S):
    X, T = S['X'], S['T']
    cy, zw, w = float(S['cy']), float(S['z_waist']), float(S['w'])
    c = X[T].mean(1)
    th = np.arctan2(-c[:, 0], -(c[:, 1] - cy)) % (2 * math.pi)
    z = c[:, 2]
    z_bot = float(S['z_bot'])
    sp = S['shoulder']
    z_sbtop = z_bot + 0.45 * (sp[2] - z_bot)
    a0, a1, a2 = CUT['side_back']
    up = np.clip((z - zw) / max(z_sbtop - zw, 1e-6), 0, 1)
    dn = np.clip((zw - z) / (CUT['hem'][2] * w), 0, 1)
    a_sb = np.where(z >= zw, a1 + (a0 - a1) * up ** 1.4, a1 + (a2 - a1) * dn)
    piece = np.where(th < CUT['underarm'], 0, np.where(th < a_sb, 1, 2))
    # above the armhole's bottom: front and back meet on the shoulder seam (the shoulder's top, a little back)
    high = z > z_sbtop
    piece = np.where(high, np.where(c[:, 1] < cy + 0.004, 0, 2), piece)
    piece = np.where((z > z_bot) & (z <= z_sbtop) & (th < CUT['underarm']), 0, piece)
    # the hem: pointed in front, up over the hips, the postillion behind
    hm = CUT['hem']
    a = np.minimum(th, 2 * math.pi - th)
    depth = np.where(a < 0.95, hm[0] - (hm[0] - hm[1]) * (a / 0.95) ** 1.5,
                     np.where(a < 1.95, hm[1], hm[1] + (hm[2] - hm[1]) * habit._ss(1.95, 2.65, a)))
    keep = z > zw - depth * w
    # the neckline: the base of the neck (cut a cloth's width up at the front's pit)
    # the darts: each splits the front below its tip (dart side: 0 toward the middle, 1 beyond)
    ap = S['apex']
    th_ap = math.atan2(-ap[0], -(ap[1] - cy)) % (2 * math.pi)
    side = np.zeros(len(T), int)
    darts = []
    for k in range(2):
        z_tip = ap[2] - CUT['dart_tip_below_apex'][k]
        z_foot = zw - CUT['dart_foot'][k]
        at = th_ap + CUT['dart_theta'][k]
        darts.append((at, z_tip, z_foot))
        side += ((piece == 0) & (th > at)).astype(int)
    return piece, keep, side, darts, th_ap


def split_vertices(T, cut_edge):
    """Open the mesh along the cut edges: corners of two triangles meeting on an uncut edge are one point, and each
    class of corners joined that way becomes its own copy of the vertex (Botsch et al. 2010, cutting a mesh)."""
    m = len(T)
    parent = np.arange(3 * m)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    edges = {}
    for f in range(m):
        for k in range(3):
            a, b = T[f, k], T[f, (k + 1) % 3]
            edges.setdefault((min(a, b), max(a, b)), []).append((f, k, (k + 1) % 3))
    for (a, b), fs in edges.items():
        if len(fs) != 2 or cut_edge(a, b, fs[0][0], fs[1][0]):
            continue
        (f, ka, kb), (g, la, lb) = fs
        for v in (a, b):
            cf = 3 * f + (ka if T[f, ka] == v else kb)
            cg = 3 * g + (la if T[g, la] == v else lb)
            ra, rb = find(cf), find(cg)
            if ra != rb:
                parent[ra] = rb
    roots = np.array([find(i) for i in range(3 * m)])
    uniq, inv = np.unique(roots, return_inverse=True)
    newT = inv.reshape(m, 3)
    src = np.zeros(len(uniq), int)
    src[newT.ravel()] = T.ravel()
    return newT, src


def fair_cuts(X, T, cut_edge, rounds=20):
    """The cuts, which the grid gives as stair-steps, faired into smooth lines before the pieces are opened: every point on
    a seam, a dart or a raw edge (hem, armhole, neck) is moved toward the middle of its two neighbours along that line,
    the lines' ends and the middles (x = 0) held. Both edges of a seam move together, so they keep their length pair
    (a stair-step cut is the sawtooth of the triangle filter: two frames mixed, the grid's and the seam's)."""
    pos = {}
    for f in range(len(T)):
        for k in range(3):
            a, b = T[f, k], T[f, (k + 1) % 3]
            pos.setdefault((min(a, b), max(a, b)), []).append(f)
    nb = {}
    for (a, b), fs in pos.items():
        line = len(fs) == 1 or (len(fs) == 2 and cut_edge(a, b, fs[0], fs[1]))
        if line and not (abs(X[a, 0]) < 0.002 and abs(X[b, 0]) < 0.002):
            nb.setdefault(a, set()).add(b)
            nb.setdefault(b, set()).add(a)
    move = [v for v, n in nb.items() if len(n) == 2 and abs(X[v, 0]) > 0.002]
    if not move:
        return X
    X = X.copy()
    mv = np.array(move)
    n2 = np.array([sorted(nb[v]) for v in move])
    for _ in range(rounds):
        X[mv] = 0.5 * X[mv] + 0.25 * (X[n2[:, 0]] + X[n2[:, 1]])
    return X


Q_MIN = 0.05      # a triangle's quality 4 sqrt3 A / sum l^2 below this after fairing is a sliver (an equilateral is 1)


def tri_quality(X, T):
    e = [np.linalg.norm(X[T[:, (k + 1) % 3]] - X[T[:, k]], axis=1) for k in range(3)]
    A = 0.5 * np.linalg.norm(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), axis=1)
    return 4 * math.sqrt(3) * A / np.maximum(e[0] ** 2 + e[1] ** 2 + e[2] ** 2, 1e-30)


def collapse_slivers(X, T, rounds=10):
    """Fairing slides each stair-step corner onto the faired line, and the triangle that held the corner is left flat
    (124 of 10,080 below quality 0.05, down to 0.002; 90 of their lone points on seams and darts, thrown about 1,000%
    in a solve's first step: woven local solver thread, PR 154). Each sliver's shortest edge is collapsed: its point
    that is not on the middle line (x = 0) is merged into the other, and the triangles that close up are dropped.
    Returns T with merged indices and the mask of the triangles kept (rows of the input T)."""
    T = T.copy()
    keep = np.ones(len(T), bool)
    for _ in range(rounds):
        q = tri_quality(X, T)
        bad = np.where(keep & (q < Q_MIN))[0]
        if not len(bad):
            break
        rep = np.arange(len(X))
        used = set()
        for f in bad:
            tri = T[f]
            L = [np.linalg.norm(X[tri[(k + 1) % 3]] - X[tri[k]]) for k in range(3)]
            k = int(np.argmin(L)); a, b = tri[k], tri[(k + 1) % 3]
            if a in used or b in used:
                continue
            if abs(X[a, 0]) < 0.002 and abs(X[b, 0]) < 0.002:
                continue
            src, dst = (a, b) if abs(X[a, 0]) >= 0.002 else (b, a)
            rep[src] = dst; used.update((a, b))
        T = rep[T]
        keep &= (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
    return T, keep


def cut_and_flatten(S, iters):
    X, T = S['X'], S['T']
    piece, keep, side, darts, th_ap = labels(S)
    T = T[keep]
    piece, side = piece[keep], side[keep]
    zmid = X[T].mean(1)[:, 2]

    def cut_edge(a, b, f, g):
        if piece[f] != piece[g]:
            return True
        if piece[f] == 0 and side[f] != side[g]:
            k = min(side[f], side[g])          # the dart between strips k and k + 1
            z = 0.5 * (X[a, 2] + X[b, 2])
            return darts[k][2] < z < darts[k][1]
        return False
    X = fair_cuts(X, T, cut_edge)
    T, ok = collapse_slivers(X, T)
    T, piece, side = T[ok], piece[ok], side[ok]
    T2, src = split_vertices(T, cut_edge)
    X2 = X[src]
    out = {}
    U = np.zeros((len(X2), 2))
    for p in range(len(PIECES)):
        tri = T2[piece == p]
        vs = np.unique(tri)
        re = -np.ones(len(X2), int)
        re[vs] = np.arange(len(vs))
        t = re[tri]
        x = X2[vs]
        u = tension.flatten(x, t, iters=iters, pin=int(np.argmin(x[:, 2])))
        U[vs] = u
    return dict(X=X2, T=T2, T0=T, U=U, src=src, piece=piece, side=side, darts=np.array(darts), th_ap=np.float64(th_ap))


# ------------------------------------------------------------------ stage 4: read the pattern
def _frames(X, T, U):
    P, ex, ey, nr = tension.local_frames(X, T)
    Q = U[T]
    Du = np.stack([Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]], axis=2)
    Dx = np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]], axis=2)
    J = Dx @ np.linalg.inv(Du)                 # flat -> the triangle's own 3D frame
    return J, ex, ey


def grain_modes(X, T, U, g):
    """The strain the body asks of the flat cut, in the grain frame: warp (along g), weft, and shear (bias)."""
    J, ex, ey = _frames(X, T, U)
    C = np.transpose(J, (0, 2, 1)) @ J
    E = 0.5 * (C - np.eye(2))
    gp = np.array([-g[1], g[0]])
    warp = np.einsum('a,mab,b->m', g, E, g)
    weft = np.einsum('a,mab,b->m', gp, E, gp)
    shear = 2 * np.einsum('a,mab,b->m', g, E, gp)
    return warp, weft, shear


def _pct(v, A, q):
    o = np.argsort(v)
    c = np.cumsum(A[o]) / A.sum()
    return float(v[o][np.searchsorted(c, q)])


def read_pattern(S, C):
    X, T, U, T0, piece, side, src = C['X'], C['T'], C['U'], C['T0'], C['piece'], C['side'], C['src']
    cy, zw = float(S['cy']), float(S['z_waist'])
    darts = C['darts']
    A = tension.areas(X, T)
    rep = {'pieces': {}, 'seams': {}, 'darts': []}
    grain = {}
    for p, name in enumerate(PIECES):
        f = piece == p
        vs = np.unique(T[f])
        x, u = X[vs], U[vs]
        # the grain: along the middle's edge for the front and back (cut on the straight grain), and for the side
        # body the flat image of the plumb line
        if name in ('front', 'back'):
            mid = vs[np.abs(X[vs, 0]) < 0.004]
            lo, hi = mid[np.argmin(X[mid, 2])], mid[np.argmax(X[mid, 2])]
            g = U[hi] - U[lo]
        else:
            J, ex, ey = _frames(X, T[f], U)
            up = np.stack([ex[:, 2], ey[:, 2]], 1)
            gl = np.einsum('mab,mb->ma', np.linalg.inv(J), up)
            g = (gl * A[f][:, None]).sum(0)
        g = g / np.linalg.norm(g)
        grain[name] = g
        warp, weft, shear = grain_modes(X, T[f], U, g)
        s1, s2, _, _ = tension.principal(X, T[f], U)
        a = A[f]
        stiff = np.maximum(np.abs(warp), np.abs(weft))
        e_st = float((a * (warp ** 2 + weft ** 2)).sum())
        e_sh = float((a * (0.5 * shear) ** 2 * 2).sum())
        rep['pieces'][name] = {
            'area_cm2': float(a.sum() * 1e4),
            'height_cm': float((u[:, 1].max() - u[:, 1].min()) * 100), 'width_cm': float((u[:, 0].max() - u[:, 0].min()) * 100),
            'warp_p95': _pct(np.abs(warp), a, 0.95), 'weft_p95': _pct(np.abs(weft), a, 0.95),
            'shear_p95_deg': math.degrees(_pct(np.abs(shear), a, 0.95)),
            'stiff_share_of_strain_energy': e_st / max(e_st + e_sh, 1e-30),
            'tension_share': float(a[s1 > 1.01].sum() / a.sum()), 'compression_share': float(a[s2 < 0.99].sum() / a.sum()),
            'stretch_p95': _pct(s1, a, 0.95), 'gather_p5': _pct(s2, a, 0.05),
        }
    # seam pairs: every original edge whose two triangles were cut apart, as it lies in each flat piece
    rows = {}
    pos = {}
    for f in range(len(T0)):
        for k in range(3):
            a, b = T0[f, k], T0[f, (k + 1) % 3]
            pos.setdefault((min(a, b), max(a, b)), []).append((f, k))
    for (a, b), fs in pos.items():
        if len(fs) != 2:
            continue
        (f, k), (g_, l) = fs
        if T[f, k] == T[g_, l] or T[f, k] == T[g_, (l + 1) % 3] and T[f, (k + 1) % 3] == T[g_, l]:
            continue                       # not cut
        if piece[f] == piece[g_] and side[f] == side[g_]:
            continue
        if piece[f] != piece[g_]:
            pf, pg = sorted([(PIECES[piece[f]], f, k), (PIECES[piece[g_]], g_, l)])
            name = '%s / %s' % (pf[0], pg[0])
        else:
            kd = min(side[f], side[g_])
            lo_, hi_ = (f, k), (g_, l)
            if side[f] > side[g_]:
                lo_, hi_ = hi_, lo_
            pf, pg = ('leg in',) + lo_, ('leg out',) + hi_
            name = 'dart %d legs' % (kd + 1)
        def flen(fk):
            ff, kk = fk[1], fk[2]
            return float(np.linalg.norm(U[T[ff, kk]] - U[T[ff, (kk + 1) % 3]]))
        r = rows.setdefault(name, [0.0, 0.0, 0.0, pf[0], pg[0]])
        r[0] += flen(pf)
        r[1] += flen(pg)
        r[2] += float(np.linalg.norm(X[T[f, k]] - X[T[f, (k + 1) % 3]]))
    for name, (la, lb, l3, ea, eb) in sorted(rows.items()):
        rep['seams'][name] = {'edges': [ea, eb], 'flat_cm': [la * 100, lb * 100], 'on_body_cm': l3 * 100,
                              'difference_cm': (la - lb) * 100}
    # the darts: how far the legs open at the waist (the intake, for this half) and the angle at the tip
    for k, (at, z_tip, z_foot) in enumerate(darts):
        f0 = (piece == 0)
        copies = {}
        for f in np.nonzero(f0)[0]:
            for kk in range(3):
                copies.setdefault(src[T[f, kk]], set()).add(T[f, kk])
        pairs = []
        for v, cs in copies.items():
            if len(cs) == 2 and z_foot < X[T[0, 0]][2] + 9:
                c = sorted(cs)
                th = math.atan2(-X[c[0], 0], -(X[c[0], 1] - cy)) % (2 * math.pi)
                if abs(th - at) < 0.25 and z_foot - 0.005 < X[c[0], 2] < z_tip + 0.005:
                    pairs.append((X[c[0], 2], c[0], c[1]))
        if not pairs:
            rep['darts'].append({'dart': k + 1, 'found': False})
            continue
        pairs.sort()
        zz = np.array([q[0] for q in pairs])
        gap = np.array([np.linalg.norm(U[q[1]] - U[q[2]]) for q in pairs])
        iw = int(np.argmin(np.abs(zz - zw)))
        top = [q for q in pairs if q[0] < z_tip + 0.005][-1]
        # the tip: the top of the slit; the angle between the legs from the tip to the waist
        tipU = 0.5 * (U[top[1]] + U[top[2]])
        va, vb = U[pairs[iw][1]] - tipU, U[pairs[iw][2]] - tipU
        ang = math.degrees(math.acos(np.clip(va @ vb / max(np.linalg.norm(va) * np.linalg.norm(vb), 1e-12), -1, 1)))
        rep['darts'].append({'dart': k + 1, 'found': True, 'intake_waist_cm': float(gap[iw] * 100),
                             'intake_max_cm': float(gap.max() * 100), 'at_height_cm_from_waist': float((zz[int(np.argmax(gap))] - zw) * 100),
                             'length_cm': float((z_tip - z_foot) * 100), 'tip_angle_deg': ang})
    return rep, grain


# ------------------------------------------------------------------ pictures
def draw(S, C, grain, rep, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    X, T, U, piece = C['X'], C['T'], C['U'], C['piece']
    cols = ['#d1495b', '#00798c', '#edae49']
    fig, axs = plt.subplots(2, 3, figsize=(15, 14))
    for row, (title, fn, vmax) in enumerate([('demand on the grain (warp/weft, the stiff modes)', 'stiff', 0.03),
                                             ('demand in shear (bias: what the iron can shrink or stretch in), degrees', 'shear', 8.0)]):
        for p, name in enumerate(PIECES):
            ax = axs[row, p]
            f = piece == p
            warp, weft, shear = grain_modes(X, T[f], U, grain[name])
            v = np.maximum(np.abs(warp), np.abs(weft)) if fn == 'stiff' else np.degrees(np.abs(shear))
            g0 = grain[name]
            Rm = np.array([[g0[1], -g0[0]], [g0[0], g0[1]]])      # (grain up the sheet, as in the pattern)
            pc = PolyCollection((U @ Rm.T)[T[f]] * 100, array=v, cmap='magma_r', clim=(0, vmax), edgecolors='none')
            ax.add_collection(pc)
            ax.autoscale(); ax.set_aspect('equal')
            g = np.array([0.0, 1.0])
            c = (U @ Rm.T)[np.unique(T[f])].mean(0) * 100
            ax.annotate('', c + g * 12, c - g * 12, arrowprops=dict(arrowstyle='<->', lw=2, color='k'))
            ax.text(*(c + g * 13), 'grain', fontsize=9)
            r = rep['pieces'][name]
            ax.set_title('%s\nwarp p95 %.1f%%  weft p95 %.1f%%  shear p95 %.1f deg' % (
                name, 100 * r['warp_p95'], 100 * r['weft_p95'], r['shear_p95_deg']), fontsize=10)
            ax.set_xlabel('cm')
            plt.colorbar(pc, ax=ax, fraction=0.04)
        axs[row, 0].set_ylabel(title)
    fig.suptitle('Riding habit bodice, quick repattern (her right half, EXPERIMENTAL): the flat pieces and what the body still asks of them', fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'pattern-modes.png'), dpi=80)
    plt.close(fig)
    # the cut on the body: front, side, back
    fig, axs = plt.subplots(1, 3, figsize=(15, 7))
    c3 = X[T].mean(1)
    for ax, (title, i, j, sgn, keepf) in zip(axs, [('front', 0, 2, 1, c3[:, 1] < float(S['cy']) + 0.02),
                                                   ('side (her right)', 1, 2, -1, np.ones(len(T), bool)),
                                                   ('back', 0, 2, -1, c3[:, 1] > float(S['cy']) - 0.02)]):
        P = X[T][:, :, [i, j]].copy()
        P[:, :, 0] *= sgn
        depth = c3[:, {0: 1, 1: 0}[i]] * (1 if title != 'back' else -1)
        if title.startswith('side'):
            depth = c3[:, 0]
        o = np.argsort(-depth) if title != 'side (her right)' else np.argsort(depth)
        o = o[keepf[o]]
        pc = PolyCollection(P[o] * 100, facecolors=[cols[k] for k in piece[o]], edgecolors='none')
        ax.add_collection(pc); ax.autoscale(); ax.set_aspect('equal'); ax.set_title(title)
    fig.suptitle('The cut on the corseted body: front (red), side body (teal), back (yellow); darts and seams are the cuts', fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'pieces-on-body.png'), dpi=80)
    plt.close(fig)


def draw_pattern(C, grain, rep, out):
    """The flat pattern as a cutter lays it: each piece turned so its grain runs up the sheet, outlines only, in cm."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    T, U, piece = C['T'], C['U'], C['piece']
    fig, ax = plt.subplots(figsize=(16, 8))
    x0 = 0.0
    cols = ['#d1495b', '#00798c', '#c98d1a']
    for p, name in enumerate(PIECES):
        f = piece == p
        g = grain[name]
        Rm = np.array([[g[1], -g[0]], [g[0], g[1]]])      # turns g onto +y
        u = (U @ Rm.T) * 100
        e = {}
        for t in T[f]:
            for k in range(3):
                a, b = t[k], t[(k + 1) % 3]
                key = (min(a, b), max(a, b))
                e[key] = e.get(key, 0) + 1
        vs = np.unique(T[f])
        dx = x0 - u[vs, 0].min()
        dy = -u[vs, 1].min()
        for (a, b), c in e.items():
            if c == 1:
                ax.plot([u[a, 0] + dx, u[b, 0] + dx], [u[a, 1] + dy, u[b, 1] + dy], color=cols[p], lw=1.2)
        cx = u[vs, 0].mean() + dx
        ax.annotate('', (cx, dy + u[vs, 1].max() - 4), (cx, dy + u[vs, 1].min() + 4),
                    arrowprops=dict(arrowstyle='<->', lw=1.5, color='k'))
        r = rep['pieces'][name]
        ax.text(cx + 1, dy + u[vs, 1].mean(), '%s\ncut 2\ngrain' % name, fontsize=10)
        x0 = u[vs, 0].max() + dx + 6
    ax.set_aspect('equal')
    ax.set_xlabel('cm')
    ax.grid(alpha=0.3)
    d = rep['darts']
    ax.set_title('Riding habit bodice, quick repattern (EXPERIMENTAL), half pattern: front with two darts, side body, back, '
                 'basque cut in one. Dart 1 %.1f cm at the waist (tip %.0f deg), dart 2 %.1f cm (tip %.0f deg). No seam allowance drawn.'
                 % (d[0]['intake_waist_cm'], d[0]['tip_angle_deg'], d[1]['intake_waist_cm'], d[1]['tip_angle_deg']), fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'pattern.png'), dpi=90)
    plt.close(fig)


def main():
    out = sys.argv[1]
    quick = '--quick' in sys.argv
    os.makedirs(out, exist_ok=True)
    times = {}
    d = np.load(MESH)
    V, F = d['body_v'].astype(float), d['body_f'].astype(int)
    kmesh = _key(V, F)
    m, t, hit = cached(out, 'measure', _key(kmesh, _code(measure_trunk)), lambda: measure_trunk(V, F))
    times['measure'] = (round(t, 1), 'cached' if hit else 'built')
    ease, fabrics = spec_ease()
    S, t, hit = cached(out, 'shell', _key(kmesh, m['R'], ease, CUT, _code(build_shell, landmarks, corset)),
                       lambda: build_shell(V, F, m, ease, fabrics))
    times['shell'] = (round(t, 1), 'cached' if hit else 'built')
    iters = 25 if quick else 80
    C, t, hit = cached(out, 'cut', _key(S['X'], S['T'], CUT, iters, _code(labels, split_vertices, fair_cuts, collapse_slivers, cut_and_flatten)),
                       lambda: cut_and_flatten(S, iters))
    times['cut and flatten'] = (round(t, 1), 'cached' if hit else 'built')
    t0 = time.time()
    rep, grain = read_pattern(S, C)
    draw(S, C, grain, rep, out)
    draw_pattern(C, grain, rep, out)
    times['read and draw'] = (round(time.time() - t0, 1), 'built')
    M = habit.Measure(H, float(m['cy']), m['zs'], m['R'], float(m['z_waist']))
    M.table()
    rep['body'] = {k: (float(v) * 100 if k.startswith(('waist', 'bust', 'hip', 'length')) and 'ratio' not in k else float(v))
                   for k, v in M.report().items()}
    rep['body']['units'] = 'girths and lengths in cm'
    rep['landmarks_m'] = {'z_waist': float(S['z_waist']), 'z_pit': float(S['z_pit']), 'apex': S['apex'].tolist(),
                          'shoulder': S['shoulder'].tolist()}
    rep['times_s'] = times
    rep['cut'] = CUT
    json.dump(rep, open(os.path.join(out, 'report.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
