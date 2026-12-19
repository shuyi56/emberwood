"""The woven local solver (woven.py) tuned and measured on test pieces (EXPERIMENTAL; no garment is changed).

Three tests, each its own cached stage (OUT/cache, keyed on its inputs, the Rust core's source and this code):

1. Half bodice. The habit bodice's repattern (repattern.py: front with two darts, side body, back), on the corseted
   body, sewn at every seam and dart, centre front and back on the mirror plane, under gravity. Four solves:
     old      today's local solver (blender/shared/fabric.py): isotropic, every edge at its ARAP flat length, bend ties,
              seams tied point to point by index, MeshBody;
     arap     the woven model on the ARAP (isotropic) flattening: grain, shear and lock, but the old rest shape;
     quick    the woven model started from the embedding (the net flattening, seams eased by share), a short run;
     full     the same as quick run to rest (the reference).
   Each against full: point error (RMS, worst, mm), the strain fields (warp, weft, shear, share past the lock), the
   seams, and the time. The step sweep (SWEEP) runs the woven model at other steps, walks and lengths against full,
   which is how QUICK was chosen. Then the spectral check (John's rule): how much of the displacement from the embedding the
   first 16 and 32 modes of each piece carry (codesign_spectral.modes), i.e. whether a modal solve could stand in.
2. Roll strip. A wool strip with a roll line along it, squeezed 40 % across so it must buckle. Unsigned bending
   (fabric.py's ties) from a start flat to the eye (three noise seeds), unsigned from a start that stores the side (a
   small curl), and signed hinges with the stored rest curl (two seeds). Read per column: which side the roll line
   went (its height over the held edges), columns on the wrong side, flips along the roll, and how many waves the
   strip makes across its width (one is a roll; more is wrinkling).
3. Layers. The front in three layers (silk lining on the shell, cotton interlining, wool face), each its own net on
   its own offset surface, the one beneath a one-sided floor; joined only at the piece's edges (flat-lined). Read:
   the gap between layers (min, off the rim, p5), the slip of each layer on the one beneath (p95; fishnet_pieces.py's
   march found 2.6 mm lining to face and 1.8 mm interlining to face: compared after the fact), and where it still
   moves one step after it settles.

After every solve: the contour sheet (sections at five heights against the start and the reference, front and side
profiles, the strain and bend maps on the flat) and the triangle filter (per seam: the two edges' lengths and strains,
evenness, sawtooth and end concentration; clusters of locked shear or compressed threads, with where they sit).

    python3 tools/solvers/cloth/woven_bench.py OUT [--quick] [--repattern RP_OUT]

--quick: the bodice's quick and old solves (the reference read from its cache, solved if it is not there), the roll
strip; no sweep, no ARAP or long fabric.py solve, no layers. bench.json lists the seconds of every stage.

Sliver triangles are dropped first (clean_cut), a guard: repattern now collapses them in the cut (aec2700d; it
left 124 before), so the current cut drops none.
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'blender', 'shared'))
import woven as WV  # noqa: E402
import repattern as RP  # noqa: E402
import codesign_net as CN  # noqa: E402
import codesign_spectral as CS  # noqa: E402

# Steps (the step sweep in bench.json). Woven wool is nearly inextensible (15,000 N/m on the warp), so how far the
# Gauss-Seidel walks converge, not the material, sets how soft the cloth is unless the steps are small and the walks
# many. Small steps with one walk beat fewer steps with more walks for the same cost (Macklin et al. 2019, "Small Steps
# in Physics Simulation"; here 1/9600 s x 1 walk lands 1.4 mm from 1/2400 s x 16 walks, 1/2400 s x 4 walks 4.5 mm).
# An under-converged solve is soft, the bodice slides down the body under gravity, and the body's friction then holds
# it there: a stiff polish afterwards does not bring it back (quick + 0.1 s at the full settings: still 8.3 mm RMS off).
# So the quick solve keeps the full solve's step and walks and only runs shorter: the embedding starts it near rest.
FULL = (1.0 / 9600, 4, 1.0)        # the reference: step (s), walks a step, longest run (s; it stops at rest first)
QUICK = (1.0 / 9600, 4, 0.15)      # the quick solve: chosen from the sweep (SWEEP, bench.json)
SWEEP = [(1.0 / 9600, 4, 0.05), (1.0 / 9600, 4, 0.1), (1.0 / 9600, 4, 0.25), (1.0 / 4800, 4, 0.15),
         (1.0 / 9600, 1, 0.25), (1.0 / 4800, 1, 0.25), (1.0 / 2400, 4, 0.25), (1.0 / 2400, 1, 0.25)]
H_STEP, ITER = QUICK[0], QUICK[1]  # the roll strip runs at the quick solve's step
LAYER_STEP = (1.0 / 4800, 4, 0.5)  # the three layers (three sheets: a coarser step keeps the run under two minutes)
SETTLE_DAMP = 0.35                 # fabric.py's settle damping (share of speed lost per 1/60 s)
TOL_V = 1e-4                       # m/s: at rest when the fastest point moves slower than this
SEW = (1e-4, 0.0, 0.3)             # sew compliance from, to, seconds (fabric.py's ramp; GUESSED loose end)
BODY_REACH = 0.012               # m: the body sample search (and grid cell); samples are 3-6 mm apart
BODY_GAP = 0.5 * WV.MATERIALS['wool']['t']


def code_key(*fns):
    return RP._code(*fns)


def key(*parts):
    """A stage key over arrays, lists of arrays and scalars (RP._key on a list would hash its repr, which numpy cuts
    short for long arrays)."""
    flat = []

    def walk(p):
        if isinstance(p, (list, tuple)):
            flat.append('[%d' % len(p))
            for q in p:
                walk(q)
        elif isinstance(p, np.ndarray):
            flat.append(np.ascontiguousarray(p))
        else:
            flat.append(p)
    for p in parts:
        walk(p)
    return RP._key(*flat)


# ------------------------------------------------------------------ stage: the cut and the nets
def load_cut(rp_out):
    d = np.load(RP.MESH)
    V, F = d['body_v'].astype(float), d['body_f'].astype(int)
    kmesh = RP._key(V, F)
    m, _, _ = RP.cached(rp_out, 'measure', RP._key(kmesh, RP._code(RP.measure_trunk)), lambda: RP.measure_trunk(V, F))
    ease, fabrics = RP.spec_ease()
    S, _, _ = RP.cached(rp_out, 'shell', RP._key(kmesh, m['R'], ease, RP.CUT, RP._code(RP.build_shell, RP.landmarks,
                                                                                       RP.corset)),
                        lambda: RP.build_shell(V, F, m, ease, fabrics))
    C, _, _ = RP.cached(rp_out, 'cut', RP._key(S['X'], S['T'], RP.CUT, 80,
                                               RP._code(RP.labels, RP.split_vertices, RP.fair_cuts, RP.cut_and_flatten)),
                        lambda: RP.cut_and_flatten(S, 80))
    return S, C, ease


def nets(out, S, C, X=None, tag='face'):
    """Each piece's flat cut as a Chebyshev net (codesign_net.net_flatten), started from the ARAP cut turned onto the
    piece's grain (warp along flat x). X: the surface the net is laid on (default the cut's own). Returns the net U and
    the ARAP U turned the same way, both [n, 2] over the whole cut, and the seconds spent."""
    X = C['X'] if X is None else X
    _, grain = RP.read_pattern(S, C)
    Un, Ua = np.zeros((len(X), 2)), np.zeros((len(X), 2))
    t_all = 0.0
    for p, name in enumerate(RP.PIECES):
        vs, Tp = CS.piece_mesh(C, p)
        U0 = CN.turn(C['U'][vs], grain[name], 0.0)
        r, t, _ = RP.cached(out, 'net-%s-%s' % (tag, name.replace(' ', '_')),
                            RP._key(X[vs], Tp, U0, CN.ITERS, CN.BETA, CN.LOCK_DEG, code_key(CN.net_flatten, CN.lock)),
                            lambda: CN.net_flatten(X[vs], Tp, U0))
        t_all += t
        Un[vs] = r['U']
        Ua[vs] = U0
    return Un, Ua, t_all


def collider(S, ease):
    """The body under the bodice: the shell without the spec's ease (so the linen and the corset are in it), as
    samples (points and triangle middles) with outward normals."""
    X, T = S['X'], S['T']
    cy = float(S['cy'])
    th = np.arctan2(-X[:, 0], -(X[:, 1] - cy))
    e = np.interp(X[:, 2], S['ease_z'], S['ease_v'])
    z_b = float(S['apex'][2])
    back = np.clip(-np.cos(th) / 0.5, 0, 1) * np.clip((X[:, 2] - z_b + 0.04) / 0.06, 0, 1)
    e = e + back * (ease['across_back'] - e)
    N = RP.vertex_normals(X, T)
    N *= np.sign((N[:, :2] * (X[:, :2] - [0, cy])).sum(1))[:, None]
    B = X - N * e[:, None]
    P = np.concatenate([B, B[T].mean(1)])
    Nn = np.concatenate([N, N[T].mean(1)])
    return P, Nn / np.linalg.norm(Nn, axis=1, keepdims=True), e


SLIVER_Q = 0.05     # triangle quality 4 sqrt(3) A / sum(l^2) on the flat (1: equilateral) under which a triangle is a sliver


def clean_cut(C, Un, Ua, sm):
    """Drop the cut's sliver triangles and the points only they held. repattern.fair_cuts slides each stair-step
    corner of a cut onto the faired line, so the corner's one triangle goes flat (126 of 10,080 on the habit's cut,
    quality to 0.002; 90 of their points on seams). A flat triangle has no rest shape to hold: its lone point was thrown
    1,000 % in the first steps. The point lies on the seam line between its neighbours, so dropping it keeps the
    seam's path. Returns the compacted cut, the two flats, the seams and the count dropped."""
    T, U = C['T'], Un
    e = [U[T[:, (k + 1) % 3]] - U[T[:, k]] for k in range(3)]
    A = 0.5 * np.abs(WV.cross2(e[0], -e[2]))
    q = 4 * math.sqrt(3) * A / sum((x ** 2).sum(1) for x in e)
    keep = q >= SLIVER_Q
    used = np.unique(T[keep])
    re = -np.ones(len(U), int)
    re[used] = np.arange(len(used))
    C2 = dict(C)
    C2.update(X=C['X'][used], T=re[T[keep]], src=C['src'][used], piece=C['piece'][keep], side=C['side'][keep],
              U=C['U'][used])
    sm2 = []
    for s_ in sm:
        a, b = re[s_['a']], re[s_['b']]
        both = (a >= 0) & (b >= 0)
        sm2.append(dict(s_, a=a[a >= 0], b=b[b >= 0], pairs=np.stack([a[both], b[both]], 1)))
    return C2, Un[used], Ua[used], sm2, dict(slivers=int((~keep).sum()), points=int(len(U) - len(used)),
                                             quality_min=float(q.min()))


def group_of(C):
    gv = np.zeros(len(C['X']), int)
    for k in range(3):
        gv[C['T'][:, k]] = C['piece'] * 10 + np.where(C['piece'] == 0, C['side'], 0)
    return lambda v: int(gv[v])


def seam_name(ga, gb):
    pa, pb = ga // 10, gb // 10
    if pa == pb == 0:
        return 'dart %d legs' % (max(ga % 10, gb % 10))
    return '%s / %s' % (RP.PIECES[pa], RP.PIECES[pb])


# ------------------------------------------------------------------ the solves
def woven_sheet(X0, U, T, mat, sm, mirror, body, by_share=True, iters=None):
    w = 1.0 / WV.masses(U, T, mat, len(X0))
    S = WV.make_sheet(X0, w, 'rust')
    Di, A, al, lk = WV.tri_constraints(U, T, mat)
    S.add_tris(T, Di, al, lk)
    Hh = WV.hinges(T)
    rest, ah = WV.hinge_constraints(U, T, Hh, mat)
    S.add_hinges(Hh, rest, ah)
    rows = []
    for sm_ in sm:
        if by_share:
            a, b0, b1, t, La, Lb = WV.sew_by_share(U, sm_)
        else:
            a, b0, b1, t = WV.sew_by_index(sm_)
        S.add_sews(a, b0, b1, t)
        rows.append(len(a))
    S.set_mirror(mirror)
    S.set_body(body[0], body[1], BODY_GAP, mat["friction"], BODY_REACH)
    S.set((0.0, 0.0, -9.81), 0.02, ITER if iters is None else iters, SEW[0], SEW[1], SEW[2], 0.0)
    return S, Hh


def solve_woven(X0, U, T, mat, sm, mirror, body, h, steps, iters=1):
    S, Hh = woven_sheet(X0, U, T, mat, sm, mirror, body, iters=iters)
    t = time.time()
    k, hist = S.settle(h, steps, TOL_V * h, SETTLE_DAMP)
    return dict(X=S.pos, steps=np.int64(k), seconds=np.float64(time.time() - t), hist=np.array(hist),
                measures=S.tri_measures(), bend=S.hinge_angles(), H=Hh)


def solve_old(X0, Ua, T, sm, mirror, body, h, steps, iters=1):
    """Today's local solver, as the garment scripts call it: Fabric.mesh with the ARAP flat as rest, seams by index
    (Fabric.sew), MeshBody, settle's damping; the mirror held by setting x = 0 after each step (fabric.py has no mirror)."""
    import fabric as xf
    f = xf.Fabric(X0, dict(gravity=(0.0, 0.0, -9.81), walk='gauss-seidel', iterations=iters))
    f.mesh(T, rest_pos=Ua)
    I = np.concatenate([WV.sew_by_index(s)[0] for s in sm])
    J = np.concatenate([WV.sew_by_index(s)[1] for s in sm])
    f.sew(I, J, SEW[0], SEW[1], SEW[2])
    body = xf.MeshBody(body[0], body[1], gap=BODY_GAP, reach=BODY_REACH)
    t = time.time()
    f.settings['damping'] = SETTLE_DAMP
    hist = []
    k = 0
    for k in range(steps):
        f.step(h, body, neutral=True)
        f.pos[mirror, 0] = 0.0
        f.prev[mirror, 0] = 0.0
        if k % 10 == 9:
            far = float(np.abs(f.pos - f.prev).max())
            hist.append(far)
            if far < TOL_V * h:
                break
    return dict(X=f.pos.copy(), steps=np.int64(k + 1), seconds=np.float64(time.time() - t), hist=np.array(hist))


# ------------------------------------------------------------------ gauges
def measures_of(X, U, T, mat):
    """Warp, weft stretch and shear (deg) of X against a rest U, per triangle (the woven model's own measures)."""
    Di, A, _, _ = WV.tri_constraints(U, T, mat)
    e1, e2 = X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]
    D = Di.reshape(-1, 2, 2)
    f1 = e1 * D[:, 0, 0, None] + e2 * D[:, 1, 0, None]
    f2 = e1 * D[:, 0, 1, None] + e2 * D[:, 1, 1, None]
    l1, l2 = np.linalg.norm(f1, axis=1), np.linalg.norm(f2, axis=1)
    sh = np.degrees(np.arcsin(np.clip((f1 * f2).sum(1) / (l1 * l2), -1, 1)))
    return l1 - 1, l2 - 1, sh, A


def wpct(v, A, q):
    o = np.argsort(v)
    c = np.cumsum(A[o]) / A.sum()
    return float(v[o][min(np.searchsorted(c, q), len(v) - 1)])


def field_stats(X, U, T, mat):
    w, f, s, A = measures_of(X, U, T, mat)
    lock = mat['lock']
    return dict(warp_p95_pct=100 * wpct(np.abs(w), A, 0.95), weft_p95_pct=100 * wpct(np.abs(f), A, 0.95),
                warp_compressed_share=float(A[w < -0.01].sum() / A.sum()),
                weft_compressed_share=float(A[f < -0.01].sum() / A.sum()),
                shear_p95_deg=wpct(np.abs(s), A, 0.95), shear_max_deg=float(np.abs(s).max()),
                past_lock_share=float(A[np.abs(s) > lock].sum() / A.sum()))


def seam_filter(X, U, sm, names, Hh=None, bend=None):
    """The triangle filter on the seams: per seam the two edges' rest (flat) and solved lengths, each edge's strain
    per segment along the seam, its evenness, where the strain gathers (an end holding over 40 % of the length change
    of the seam's last fifth is a cone: unequal lengths not eased), sign changes (sawtooth: mixed frames), and the
    widest gap between sewn points (mm)."""
    out = {}
    for s, nm in zip(sm, names):
        row = {}
        segs = {}
        for side in ('a', 'b'):
            idx = s[side]
            r = np.linalg.norm(np.diff(U[idx], axis=0), axis=1)
            l = np.linalg.norm(np.diff(X[idx], axis=0), axis=1)
            st = l / np.maximum(r, 1e-12) - 1
            segs[side] = st
            d = l - r
            n5 = max(1, len(d) // 5)
            tot = np.abs(d).sum() + 1e-12
            row[side] = dict(rest_cm=100 * float(r.sum()), solved_cm=100 * float(l.sum()),
                             strain_mean_pct=100 * float(l.sum() / r.sum() - 1), strain_sd_pct=100 * float(st.std()),
                             end_share=float(max(np.abs(d[:n5]).sum(), np.abs(d[-n5:]).sum()) / tot),
                             sign_changes=int((np.diff(np.sign(st)) != 0).sum()), segments=int(len(st)))
        a_, b0, b1, t_, _, _ = WV.sew_by_share(U, s)
        gap = np.linalg.norm(X[a_] - (X[b0] * (1 - t_[:, None]) + X[b1] * t_[:, None]), axis=1)
        row['gap_mm_max'] = 1000 * float(gap.max())
        row['ease_pct'] = 100 * (row['a']['rest_cm'] - row['b']['rest_cm']) / min(row['a']['rest_cm'], row['b']['rest_cm'])
        flags = []
        for side in ('a', 'b'):
            q = row[side]
            if q['end_share'] > 0.4 and abs(q['strain_mean_pct']) > 0.5:
                flags.append('cone at an end of edge %s (unequal lengths not eased)' % side)
            if q['sign_changes'] > 0.4 * q['segments'] and q['strain_sd_pct'] > 1.0:
                flags.append('sawtooth along edge %s (mixed frames)' % side)
        if row['gap_mm_max'] > 1.0:
            flags.append('seam open by %.1f mm' % row['gap_mm_max'])
        row['flags'] = flags
        row['segments'] = {k: (100 * v).round(2).tolist() for k, v in segs.items()}
        out[nm] = row
    return out


def clusters(X, U, T, mat, piece):
    """Where the cloth can make a triangle: triangles past the lock, or with a thread compressed past 1 %, grouped
    within 2 cm on the flat; the five largest by area, with their piece and place (cm on the flat)."""
    w, f, s, A = measures_of(X, U, T, mat)
    bad = (np.abs(s) > mat['lock']) | (w < -0.01) | (f < -0.01)
    idx = np.nonzero(bad)[0]
    if not len(idx):
        return []
    c = U[T[idx]].mean(1)
    lab = -np.ones(len(idx), int)
    k = 0
    from scipy.spatial import cKDTree
    tr = cKDTree(np.column_stack([c, piece[idx] * 10.0]))
    for i in range(len(idx)):
        if lab[i] >= 0:
            continue
        st = [i]
        lab[i] = k
        while st:
            j = st.pop()
            for m in tr.query_ball_point(np.r_[c[j], piece[idx[j]] * 10.0], 0.02):
                if lab[m] < 0:
                    lab[m] = k
                    st.append(m)
        k += 1
    out = []
    for g in range(k):
        m = lab == g
        tri = idx[m]
        kind = ('locked shear' if (np.abs(s[tri]) > mat['lock']).mean() > 0.5 else
                'compressed warp' if (w[tri] < -0.01).mean() >= (f[tri] < -0.01).mean() else 'compressed weft')
        out.append(dict(piece=RP.PIECES[int(piece[tri[0]])], area_cm2=1e4 * float(A[tri].sum()), kind=kind,
                        flat_cm=(100 * c[m].mean(0)).round(1).tolist(), worst_shear_deg=float(np.abs(s[tri]).max()),
                        worst_compression_pct=100 * float(min(w[tri].min(), f[tri].min()))))
    return sorted(out, key=lambda r: -r['area_cm2'])[:5]


def modal_share(C, X0, X1, out):
    """How much of the move from the embedding (X1 - X0) the first k modes of each piece carry (mass-weighted
    relative error of the projection; codesign_spectral.modes, cached)."""
    res = {}
    for p, name in enumerate(RP.PIECES):
        vs, Tp = CS.piece_mesh(C, p)
        Md, _, _ = RP.cached(out, 'modes-%s' % name, key(C['X'][vs], Tp, CS.K_MODES,
                                                               RP._code(CS.cotan_laplacian, CS.modes)),
                             lambda: CS.modes(C['X'][vs], Tp, CS.K_MODES))
        D = (X1 - X0)[vs]
        m = Md['m']
        row = {}
        for k in (16, 32):
            Q = CN.m_orth(Md['V'][:, :k], m)
            P = Q @ (Q.T @ (m[:, None] * D))
            row['k%d_error' % k] = float(np.sqrt((m[:, None] * (P - D) ** 2).sum() / max((m[:, None] * D ** 2).sum(),
                                                                                        1e-30)))
        row['move_rms_mm'] = 1000 * float(np.sqrt((m[:, None] * D ** 2).sum() / m.sum()))
        res[name] = row
    return res


# ------------------------------------------------------------------ the contour sheet
def layout(U, T, piece):
    """The pieces' flats side by side (each piece's own flat is centred on its own origin), 3 cm apart."""
    Ul = U.copy()
    x = 0.0
    for p in range(3):
        vs = np.unique(T[piece == p])
        lo, hi = U[vs, 0].min(), U[vs, 0].max()
        Ul[vs, 0] += x - lo
        Ul[vs, 1] -= U[vs, 1].mean()
        x += hi - lo + 0.03
    return Ul


def clay(path, T, views, title):
    """Clay views (Lambert shading, a key light from the front left) of solved sheets, front, side and back."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    names = list(views)
    fig = plt.figure(figsize=(5.5 * 3, 5.0 * len(names)))
    L = np.array([-0.4, -0.8, 0.45])
    L /= np.linalg.norm(L)
    for i, nm in enumerate(names):
        X = views[nm]
        # the half bodice and its mirror image
        Xm = X * [-1, 1, 1]
        P = np.concatenate([X[T], Xm[T][:, ::-1]])
        nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        for j, (el, az, lab) in enumerate(((0, -90, 'front'), (0, 180, 'side'), (0, 90, 'back'))):
            a = fig.add_subplot(len(names), 3, 3 * i + j + 1, projection='3d')
            sh = np.clip(np.abs(nrm @ L), 0, 1) * 0.75 + 0.2
            pc = Poly3DCollection(P, facecolors=np.repeat(sh[:, None], 3, 1) * [0.93, 0.9, 0.86], edgecolors='none')
            a.add_collection3d(pc)
            c = X.mean(0) * [0, 1, 1]
            r = 0.15
            a.set_xlim(c[0] - r, c[0] + r); a.set_ylim(c[1] - r, c[1] + r); a.set_zlim(c[2] - r, c[2] + r)
            a.set_proj_type('ortho')
            a.view_init(el, az)
            a.set_axis_off()
            a.set_title('%s, %s' % (nm, lab), fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)

def contour_sheet(path, C, U, T, results, ref, start, mat, sm, names, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation
    X0 = start
    keys = list(results)
    z = X0[:, 2]
    zs = np.linspace(np.percentile(z, 8), np.percentile(z, 92), 5)
    fig = plt.figure(figsize=(22, 13))
    gs = fig.add_gridspec(3, 6)
    cols = {'start': '0.7', 'full': 'k', 'quick': 'tab:blue', 'arap': 'tab:green', 'old': 'tab:red', 'old-full': 'tab:orange'}

    def cut_at(X, h):
        segs = []
        for tri in T:
            p = X[tri]
            d = p[:, 2] - h
            pts = []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                if (d[a] > 0) != (d[b] > 0):
                    t = d[a] / (d[a] - d[b])
                    pts.append(p[a] + t * (p[b] - p[a]))
            if len(pts) == 2:
                segs.append(pts)
        return np.array(segs)
    for i, h in enumerate(zs):
        a = fig.add_subplot(gs[0, i if i < 5 else 4])
        for nm, X in [('start', X0)] + [(k, results[k]['X']) for k in keys] + [('full', ref)]:
            sg = cut_at(X, h)
            if len(sg):
                for s_ in sg:
                    a.plot(100 * s_[:, 0], 100 * s_[:, 1], color=cols.get(nm, 'm'), lw=0.8 if nm != 'full' else 1.4,
                           ls='--' if nm == 'start' else '-')
        a.set_aspect('equal')
        a.set_title('section z = %.1f cm (top view)' % (100 * h), fontsize=8)
    a = fig.add_subplot(gs[0, 5])
    for nm, c in cols.items():
        a.plot([], [], color=c, label=nm)
    a.legend(fontsize=9)
    a.axis('off')
    a.text(0, 0.1, 'grey dashed: the embedding (start)\nblack: the full solve (reference)', fontsize=8)
    # profiles: centre front (x = 0, y < cy) and the side (largest |x|)
    a = fig.add_subplot(gs[1, 0])
    mid = np.abs(X0[:, 0]) < 5e-4
    front = mid & (X0[:, 1] < np.median(X0[:, 1]))
    back = mid & ~front
    for nm, X in [('start', X0)] + [(k, results[k]['X']) for k in keys] + [('full', ref)]:
        for sel in (front, back):
            o = np.argsort(X[sel, 2])
            a.plot(100 * X[sel, 1][o], 100 * X[sel, 2][o], color=cols.get(nm, 'm'), lw=0.9,
                   ls='--' if nm == 'start' else '-')
    a.set_aspect('equal')
    a.set_title('side profile: centre front and back (y, z cm)', fontsize=8)
    a = fig.add_subplot(gs[1, 1])
    for nm, X in [('start', X0)] + [(k, results[k]['X']) for k in keys] + [('full', ref)]:
        zz = np.linspace(z.min(), z.max(), 40)
        b = np.digitize(X[:, 2], zz)
        wide = [(-100 * X[b == i, 0].min(), 100 * zz[i - 1]) for i in range(1, len(zz)) if (b == i).any()]
        wide = np.array(wide)
        a.plot(wide[:, 0], wide[:, 1], color=cols.get(nm, 'm'), lw=0.9, ls='--' if nm == 'start' else '-')
    a.set_aspect('equal')
    a.set_title('front profile: the widest point at each height', fontsize=8)
    # strain and bend maps on the flat (the quick solve against its rest)
    q = results.get('quick', results[keys[0]])
    w, f, s, A = measures_of(q['X'], U, T, mat)
    Ul = layout(U, T, C['piece'])
    Tr = Triangulation(100 * Ul[:, 0], 100 * Ul[:, 1], T)
    for j, (val, lab, lim, cm) in enumerate(((100 * w, 'warp stretch %', 3, 'RdBu_r'), (100 * f, 'weft stretch %', 3, 'RdBu_r'),
                                             (s, 'shear deg (lock +-%d)' % mat['lock'], mat['lock'], 'PuOr'))):
        a = fig.add_subplot(gs[1, 2 + j])
        im = a.tripcolor(Tr, facecolors=val, cmap=cm, vmin=-lim, vmax=lim)
        a.set_aspect('equal')
        a.set_title('quick solve, ' + lab + ' (flat: front, side body, back)', fontsize=8)
        plt.colorbar(im, ax=a, shrink=0.6)
    a = fig.add_subplot(gs[1, 5])
    if 'bend' in q:
        Hh = q['H']
        mids = 50 * (Ul[Hh[:, 0]] + Ul[Hh[:, 1]])
        sc = a.scatter(mids[:, 0], mids[:, 1], c=np.degrees(np.abs(q['bend'])), s=1, cmap='Greys', vmin=0, vmax=30)
        plt.colorbar(sc, ax=a, shrink=0.6)
    a.set_aspect('equal')
    a.set_title('bend angle per edge, deg (flat)', fontsize=8)
    # seams: strain per segment along each edge
    a = fig.add_subplot(gs[2, :3])
    for s_, nm in zip(sm, names):
        for side, ls in (('a', '-'), ('b', '--')):
            idx = s_[side]
            r = np.linalg.norm(np.diff(U[idx], axis=0), axis=1)
            l = np.linalg.norm(np.diff(q['X'][idx], axis=0), axis=1)
            sh = np.cumsum(r) / r.sum()
            a.plot(sh, 100 * (l / r - 1), ls, lw=0.9, label='%s (%s)' % (nm, side))
    a.axhline(0, color='k', lw=0.5)
    a.set_xlabel('share along the seam')
    a.set_ylabel('strain per segment %')
    a.set_title('quick solve: each seam edge, strain along it (even = eased evenly)', fontsize=8)
    a.legend(fontsize=6, ncol=2)
    a = fig.add_subplot(gs[2, 3:])
    for k in keys:
        hh = results[k]['hist']
        a.semilogy(10 * np.arange(1, len(hh) + 1), np.maximum(1000 * hh, 1e-6), color=cols.get(k, 'm'), label=k)
    a.set_xlabel('step')
    a.set_ylabel('fastest point, mm a step')
    a.legend(fontsize=8)
    a.set_title('settling', fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


# ------------------------------------------------------------------ test 1: the half bodice
def bodice(out, S, C, ease, quick):
    t0 = time.time()
    Un, Ua, t_net = nets(out, S, C)
    times = {'nets (cached after the first run)': round(t_net, 2)}
    P, Nn, _ = collider(S, ease)
    sm = WV.seams(C['T'], C['src'], group_of(C))
    names = [seam_name(s['ga'], s['gb']) for s in sm]
    C, Un, Ua, sm, dropped = clean_cut(C, Un, Ua, sm)
    T = C['T']
    mirror = np.nonzero(np.abs(C['X'][:, 0]) < 5e-4)[0]
    mat = WV.material('wool')
    X0 = C['X']
    base = (X0, T, P, Nn, mirror, [(s['a'], s['b']) for s in sm], WV.src_key(), SETTLE_DAMP, TOL_V, SEW,
            BODY_GAP, BODY_REACH, sorted((k, v) for k, v in mat.items() if k != 'flags'))
    times['setup'] = round(time.time() - t0, 2)
    res = {}
    def n(h, t):
        return int(round(t / h))
    runs = [('quick', Un) + QUICK, ('old', Ua) + QUICK]
    if not quick:
        runs += [('full', Un) + FULL, ('arap', Ua) + FULL, ('old-full', Ua, FULL[0] * 2, FULL[1], 1.0)]
        runs += [('sweep-%d-%d-%g' % (round(1 / h), it, t), Un, h, it, t) for h, it, t in SWEEP]

    def run(tag, U, h, it, sec):
        steps = n(h, sec)
        if tag.startswith('old'):
            fn = lambda: solve_old(X0, U, T, sm, mirror, (P, Nn), h, steps, it)
            skey = key(*base[:6], U, h, it, steps, TOL_V, BODY_GAP, BODY_REACH, code_key(solve_old),
                       open(os.path.join(ROOT, 'blender', 'shared', 'fabric.py')).read())
        else:
            fn = lambda: solve_woven(X0, U, T, mat, sm, mirror, (P, Nn), h, steps, it)
            skey = key(*base, U, h, it, steps, code_key(solve_woven, woven_sheet, WV.tri_constraints,
                                                    WV.hinge_constraints, WV.sew_by_share, WV.hinges))
        r, t, hit = RP.cached(out, 'solve-%s' % tag, skey, fn)
        r = dict(r, h=h, iters=it)
        times['solve %s%s' % (tag, ' (cached)' if hit else '')] = round(float(r['seconds']), 2)
        return r
    for tag, U, h, it, sec in runs:
        res[tag] = run(tag, U, h, it, sec)
    # the reference: the full solve, from the cache in quick mode
    ref = res.get('full')
    if ref is None:          # (quick mode: the full solve is read from its cache, and run if it is not there)
        ref = run('full', Un, *FULL)
    rep = dict(seams_flat={}, solves={}, times_s=times, slivers_dropped=dropped)
    for s_, nm in zip(sm, names):
        la, lb = WV.arclen(Un, s_['a'])[-1], WV.arclen(Un, s_['b'])[-1]
        oa, ob = WV.arclen(Ua, s_['a'])[-1], WV.arclen(Ua, s_['b'])[-1]
        rep['seams_flat'][nm] = dict(net_cm=[round(100 * la, 2), round(100 * lb, 2)],
                                     arap_cm=[round(100 * oa, 2), round(100 * ob, 2)],
                                     net_ease_pct=round(100 * (la - lb) / min(la, lb), 2), points=int(len(s_['a'])))
    sweep = {}
    for tag in [t for t in res if t.startswith('sweep')]:
        r = res.pop(tag)
        d = np.linalg.norm(r['X'] - ref['X'], axis=1)
        sweep[tag] = dict(h=r['h'], iters=r['iters'], steps=int(r['steps']), seconds=round(float(r['seconds']), 2),
                          rms_mm=round(1000 * float(np.sqrt((d ** 2).mean())), 3),
                          worst_mm=round(1000 * float(d.max()), 3),
                          fields=field_stats(r['X'], Un, T, mat))
    rep['step_sweep'] = sweep
    for tag, r in res.items():
        U = Un if tag in ('quick', 'full') else Ua
        d = np.linalg.norm(r['X'] - ref['X'], axis=1)
        rep['solves'][tag] = dict(h=r['h'], iters=r['iters'], steps=int(r['steps']), seconds=round(float(r['seconds']), 2),
                                  ms_per_step=round(1000 * float(r['seconds']) / max(int(r['steps']), 1), 2),
                                  error_vs_full_mm=dict(rms=round(1000 * float(np.sqrt((d ** 2).mean())), 3),
                                                        p95=round(1000 * float(np.percentile(d, 95)), 3),
                                                        worst=round(1000 * float(d.max()), 3)),
                                  fields_on_own_rest=field_stats(r['X'], U, T, mat),
                                  fields_on_net=field_stats(r['X'], Un, T, mat),
                                  seams=seam_filter(r['X'], U, sm, names),
                                  clusters=clusters(r['X'], U, T, mat, C['piece']),
                                  move_from_start_mm_p95=round(1000 * float(np.percentile(
                                      np.linalg.norm(r['X'] - X0, axis=1), 95)), 2))
    rep['embedding_fields'] = dict(net=field_stats(X0, Un, T, mat), arap=field_stats(X0, Ua, T, mat))
    rep['spectral'] = modal_share(C, X0, ref['X'], out)
    t1 = time.time()
    show = {k: res[k] for k in ('quick', 'arap', 'old', 'old-full') if k in res}
    contour_sheet(os.path.join(out, 'bodice-contours.png'), C, Un, T, show, ref['X'], X0, mat, sm, names,
                  'Half bodice on the corseted body: the woven solver from the net embedding (quick: 1/%d s x %d, %g s) against '
                  'the full solve (1/%d s x %d, to rest), the woven model on the ARAP rest, and today\'s fabric.py'
                  % (round(1 / QUICK[0]), QUICK[1], QUICK[2], round(1 / FULL[0]), FULL[1]))
    times['contour sheet'] = round(time.time() - t1, 2)
    t1 = time.time()
    clay(os.path.join(out, 'bodice-clay.png'), T, {'the embedding (start)': X0, 'woven, quick': res['quick']['X'],
                                                  'today\'s fabric.py, same steps': res['old']['X']},
         'Half bodice (mirrored), clay: the embedding, the woven solver\'s quick solve, today\'s local solver')
    times['clay views'] = round(time.time() - t1, 2)
    return rep, (res, ref, Un, sm, names)


# ------------------------------------------------------------------ test 2: the roll strip
def roll_strip(out):
    """A wool strip 12 x 6 cm (warp along it), the roll line along its middle; its long edges are drawn 40 % closer
    over 0.5 s, so it must buckle. No gravity: only the bending and the start choose the side."""
    import woven_rs
    nx, ny, hs = 49, 25, 0.0025
    xs, ys = np.meshgrid(np.arange(nx) * hs, np.arange(ny) * hs)
    U = np.column_stack([xs.ravel(), ys.ravel()])
    idx = np.arange(nx * ny).reshape(ny, nx)
    T = np.concatenate([np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:]], 2).reshape(-1, 3),
                        np.stack([idx[:-1, :-1], idx[1:, 1:], idx[1:, :-1]], 2).reshape(-1, 3)])
    mat = WV.material('wool')
    yr = (ny // 2) * hs
    def start(curl, seed=7):
        noise = np.random.default_rng(seed).normal(0, 2e-5, nx)   # 0.02 mm per column: flat to the eye
        z = noise[None, :] + curl * np.exp(-((ys - yr) / 0.01) ** 2)
        return np.column_stack([U, z.ravel()])

    cases = {'unsigned, flat start': (0.0, False, 7), 'unsigned, flat start, seed 8': (0.0, False, 8),
             'unsigned, flat start, seed 9': (0.0, False, 9), 'unsigned, stored curl in the start': (5e-4, False, 7),
             'signed hinges, rest curl, flat start': (0.0, True, 7), 'signed hinges, rest curl, seed 8': (0.0, True, 8)}
    res = {}
    for nm, (curl, signed, seed) in cases.items():
        def run(curl=curl, signed=signed, seed=seed):
            X0 = start(curl, seed)
            w = 1.0 / WV.masses(U, T, mat, len(U))
            edge = np.concatenate([idx[0], idx[-1]])
            w[edge] = 0.0
            S = woven_rs.Sheet(X0, w)
            Di, A, al, lk = WV.tri_constraints(U, T, mat)
            S.add_tris(T, Di, al, lk)
            Hh = WV.hinges(T)
            rest, ah = WV.hinge_constraints(U, T, Hh, mat)
            if signed:
                on = (np.abs(U[Hh[:, 0], 1] - yr) < 1e-9) & (np.abs(U[Hh[:, 1], 1] - yr) < 1e-9)
                rest = np.where(on, math.radians(60.0), 0.0)   # the pad-stitched rest curl on the roll line (STYLE)
                S.add_hinges(Hh, rest, ah)
            else:
                # fabric.py's bending: a tie between each hinge's wings at its flat length, compliance matched to the
                # hinge's at small angles is not possible (it resists as the angle squared): the bend compliance of
                # the hinge is used as is, as the garment scripts do
                c0, c1 = Hh[:, 2], Hh[:, 3]
                S.add_ties(c0, c1, np.linalg.norm(U[c0] - U[c1], axis=1), ah, np.zeros(len(Hh), np.int64))
            S.set((0.0, 0.0, 0.0), 0.02, ITER, 1e-4, 0.0, 0.3, 0.0)
            P = S.pos
            n_steps = int(0.5 / H_STEP)
            t = time.time()
            for k in range(n_steps + 120):
                f = min(1.0, (k + 1) / n_steps)
                P[idx[0], 1] = 0.0 + 0.2 * (ny - 1) * hs * f
                P[idx[-1], 1] = (ny - 1) * hs * (1 - 0.2 * f)
                S.set_points(edge, P[edge])
                S.step(H_STEP, False)
            return dict(X=S.pos, seconds=np.float64(time.time() - t))
        r, _, _ = RP.cached(out, 'roll-%s' % nm.replace(' ', '_').replace(',', ''),
                            key(U, T, curl, signed, seed, H_STEP, ITER, WV.src_key(), code_key(roll_strip)), run)
        X = r['X'].reshape(ny, nx, 3)
        # which side the roll line went, per column: its height over the held edges (+: the stored side). (A signed
        # loop area cancels when the strip buckles in a W across its width.)
        side = X[ny // 2, :, 2] - 0.5 * (X[0, :, 2] + X[-1, :, 2])
        res[nm] = dict(columns=int(nx), wrong_side=int((side < 0).sum()), flips=int((np.diff(np.sign(side)) != 0).sum()),
                       roll_height_mm=(1000 * side).round(2).tolist(), seconds=round(float(r['seconds']), 2),
                       height_mm=round(1000 * float(np.abs(X[:, :, 2]).max()), 2),
                       waves_across=int(np.median([(np.diff(np.sign(np.diff(X[:, c, 2]))) != 0).sum() for c in range(nx)])))
    _draw_roll(os.path.join(out, 'roll-strip.png'), res)
    return res


def _draw_roll(path, res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1, figsize=(9, 4))
    for nm, r in res.items():
        ax.plot(r['roll_height_mm'], 'o-', ms=3, label='%s: %d of %d columns on the wrong side, %d flips'
                % (nm, r['wrong_side'], r['columns'], r['flips']))
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('column along the roll line')
    ax.set_ylabel('roll line height over the edges, mm (+: the stored side)')
    ax.legend(fontsize=7)
    ax.set_title('Roll strip squeezed 40 % across: which side each column buckles to', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ------------------------------------------------------------------ test 3: the layers
LAYERS = [('silk lining', 'lining'), ('cotton interlining', 'interlining'), ('wool', 'face')]


def layers(out, S, C, ease):
    import woven_rs
    p = 0
    vs, Tp = CS.piece_mesh(C, p)
    _, grain = RP.read_pattern(S, C)
    U0 = CN.turn(C['U'][vs], grain['front'], 0.0)
    # the front's sliver triangles dropped, as in the bodice test (clean_cut)
    e = [U0[Tp[:, (k + 1) % 3]] - U0[Tp[:, k]] for k in range(3)]
    q = 4 * math.sqrt(3) * 0.5 * np.abs(WV.cross2(e[0], -e[2])) / sum((x ** 2).sum(1) for x in e)
    keep = q >= SLIVER_Q
    side_f = C['side'][C['piece'] == p][keep]
    used = np.unique(Tp[keep])
    re_ = -np.ones(len(vs), int)
    re_[used] = np.arange(len(used))
    vs, Tp, U0 = vs[used], re_[Tp[keep]], U0[used]
    Xs = C['X'][vs]
    from fishnet_pieces import offset
    mats = [WV.material(m) for m, _ in LAYERS]
    depth, Xl, Ul = 0.0, [], []
    t_net = 0.0
    for (mname, tag), mat in zip(LAYERS, mats):
        d = depth + 0.5 * mat['t']
        X = offset(Xs, Tp, d)
        r, t, _ = RP.cached(out, 'net-layer-%s' % tag, key(X, Tp, U0, CN.ITERS, CN.BETA, CN.LOCK_DEG,
                                                                code_key(CN.net_flatten, CN.lock)),
                            lambda X=X: CN.net_flatten(X, Tp, U0))
        t_net += t
        Xl.append(X)
        Ul.append(r['U'])
        depth += mat['t']
    n = len(vs)
    X0 = np.concatenate(Xl)
    P, Nn, _ = collider(S, ease)
    # the front's darts, per layer, sewn by share
    re = -np.ones(len(C['X']), int)
    re[vs] = np.arange(n)
    srcp = C['src'][vs]
    gv = np.zeros(n, int)
    for k in range(3):
        gv[Tp[:, k]] = side_f
    sm = WV.seams(Tp, srcp, lambda v: int(gv[v]))
    be = WV.boundary_edges(Tp)
    edge_pts = np.unique(np.array(list(be)).ravel())
    seam_pts = np.unique(np.concatenate([np.r_[s['a'], s['b']] for s in sm]))
    rim = np.setdiff1d(edge_pts, seam_pts)
    mirror = np.nonzero(np.abs(Xs[:, 0]) < 5e-4)[0]

    def run():
        w = np.concatenate([1.0 / WV.masses(Ul[k], Tp, mats[k], n) for k in range(3)])
        Sh = woven_rs.Sheet(X0, w)
        Hall = []
        for k in range(3):
            Di, A, al, lk = WV.tri_constraints(Ul[k], Tp, mats[k])
            Sh.add_tris(Tp + k * n, Di, al, lk)
            Hh = WV.hinges(Tp)
            rest, ah = WV.hinge_constraints(Ul[k], Tp, Hh, mats[k])
            Sh.add_hinges(Hh + k * n, rest, ah)
            for s in sm:
                a, b0, b1, t, _, _ = WV.sew_by_share(Ul[k], s)
                Sh.add_sews(a + k * n, b0 + k * n, b1 + k * n, t)
        # flat-lined: the layers joined at the piece's edges (ties at their start distance), and each a floor for the
        # next one out
        for k in range(2):
            I, J = rim + (k + 1) * n, rim + k * n
            Sh.add_ties(I, J, np.linalg.norm(X0[I] - X0[J], axis=1), np.zeros(len(I)), np.zeros(len(I), np.int64))
            gap = 0.5 * (mats[k]['t'] + mats[k + 1]['t'])
            Sh.add_floors(np.arange(n) + (k + 1) * n, np.arange(n) + k * n, np.full(n, gap), Tp + k * n)
        Sh.set_mirror(np.concatenate([mirror + k * n for k in range(3)]))
        Sh.set_body(P, Nn, 0.5 * mats[0]['t'], mats[0]['friction'], BODY_REACH)
        Sh.set((0.0, 0.0, -9.81), 0.02, LAYER_STEP[1], SEW[0], SEW[1], SEW[2], 0.0)
        t = time.time()
        k, hist = Sh.settle(LAYER_STEP[0], int(round(LAYER_STEP[2] / LAYER_STEP[0])), TOL_V * LAYER_STEP[0], SETTLE_DAMP)
        sec = time.time() - t
        Xs_ = Sh.pos
        Sh.step(LAYER_STEP[0], True)                  # (one step more: where it is still moving)
        return dict(X=Xs_, steps=np.int64(k), seconds=np.float64(sec), hist=np.array(hist),
                    still=np.linalg.norm(Sh.pos - Xs_, axis=1))
    r, _, hit = RP.cached(out, 'layers', key(X0, Tp, *Ul, P, WV.src_key(), LAYER_STEP, TOL_V, code_key(layers)), run)
    X = r['X']
    Xk = [X[k * n:(k + 1) * n] for k in range(3)]
    rep = dict(steps=int(r['steps']), seconds=round(float(r['seconds']), 2), nets_seconds=round(t_net, 2), pairs={},
               last_fastest_mm=[round(1000 * float(v), 4) for v in r['hist'][-3:]])
    from woven import cross2  # noqa
    N0 = RP.vertex_normals(Xs, Tp)
    for a, b in ((0, 1), (1, 2), (0, 2)):
        d = Xk[b] - Xk[a]
        Na = RP.vertex_normals(Xk[a], Tp)
        Na *= np.sign((Na * N0).sum(1))[:, None]
        gap = (d * Na).sum(1)
        tang0 = (X0[b * n:(b + 1) * n] - X0[a * n:(a + 1) * n])
        slip = np.linalg.norm((d - tang0) - ((d - tang0) * Na).sum(1)[:, None] * Na, axis=1)
        inner = np.setdiff1d(np.arange(n), rim)
        rep['pairs']['%s to %s' % (LAYERS[a][1], LAYERS[b][1])] = dict(
            gap_mm_min=round(1000 * float(gap.min()), 3), gap_mm_min_off_rim=round(1000 * float(gap[inner].min()), 3),
            below_gap_off_rim=int((gap[inner] < 0).sum()), gap_mm_p5=round(1000 * float(np.percentile(gap, 5)), 3),
            slip_mm_p95=round(1000 * float(np.percentile(slip, 95)), 2), slip_mm_max=round(1000 * float(slip.max()), 2))
    rep['fields'] = {LAYERS[k][1]: field_stats(Xk[k], Ul[k], Tp, mats[k]) for k in range(3)}
    mv = r['still'].reshape(3, n)
    top = np.argsort(-mv.ravel())[:20]
    lay, pt = top // n, top % n
    rep['still_moving'] = dict(fastest_mm_a_step=round(1000 * float(mv.max()), 4),
                               layers_of_fastest_20=np.bincount(lay, minlength=3).tolist(),
                               on_rim=int(np.isin(pt, rim).sum()), on_dart_seams=int(np.isin(pt, seam_pts).sum()),
                               on_mirror=int(np.isin(pt, mirror).sum()), where_cm=(100 * Xs[pt].mean(0)).round(1).tolist())
    return rep


# ------------------------------------------------------------------ main
def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    quick = '--quick' in sys.argv
    out = args[0]
    rp_out = sys.argv[sys.argv.index('--repattern') + 1] if '--repattern' in sys.argv else os.path.join(out, 'repattern')
    os.makedirs(os.path.join(out, 'cache'), exist_ok=True)
    os.makedirs(os.path.join(rp_out, 'cache'), exist_ok=True)
    t0 = time.time()
    S, C, ease = load_cut(rp_out)
    rep = dict(times_s={'cut (repattern stages)': round(time.time() - t0, 2)})
    t = time.time()
    rep['bodice'], _ = bodice(out, S, C, ease, quick)
    rep['times_s']['bodice'] = round(time.time() - t, 2)
    t = time.time()
    rep['roll_strip'] = roll_strip(out)
    rep['times_s']['roll strip'] = round(time.time() - t, 2)
    if not quick:
        t = time.time()
        rep['layers'] = layers(out, S, C, ease)
        rep['times_s']['layers'] = round(time.time() - t, 2)
    rep['materials'] = WV.MATERIALS
    rep['times_s']['total'] = round(time.time() - t0, 2)
    json.dump(rep, open(os.path.join(out, 'bench.json'), 'w'), indent=1)
    print(json.dumps({k: rep[k] for k in rep if k != 'materials'}, indent=1)[:20000])


if __name__ == '__main__':
    main()
