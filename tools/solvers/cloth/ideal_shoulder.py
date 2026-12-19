"""An idealized shoulder and upper arm, sized from her own shoulder width and the ANSUR II female ratios, and the
sleeve cap's ease measured on it from the surface's curvature (EXPERIMENTAL).

Why an idealized model: on her mesh the hanging arm lies 2.4-4.4 mm from her side, the sleeve stack is 9.9 mm, so the
arm's and the side's sleeve surfaces cross in the armpit and any gauge hops between them (sleeve_cap_gauge.py). The
mesh's arm is also not a woman's arm in proportion: measured, her upper arm is 19-25 cm round and nothing reaches past
the shoulder point (lateral reach 18.6 cm, the acromion is at 18.7). ANSUR II (1,986 women, calmcode ergonomics.csv)
gives, as ratios to the biacromial breadth (her 37.4 cm):
    bideltoid breadth          1.233  -> 46.1 cm: the deltoids reach 4.4 cm past each shoulder point   (hers: 0)
    biceps circumference, flexed 0.836 -> 31.3 cm                                                   (hers: 19-25)
    scye depth (acromial height - axilla height) 0.263 -> 9.8 cm                                     (hers: 9.0)
    shoulder-elbow length      0.915 -> 34.2 cm
So the model is built from those numbers, not from her mesh's arm:
    - a deltoid ball, radius R_D = flexed biceps girth / 2 pi (INFERRED: the girth at the deltoid taken as the flexed
      biceps girth), its outer side at half the bideltoid breadth, its top at the shoulder point's height;
    - a cone tangent to the ball down to the deltoid's insertion, 0.45 of the shoulder-elbow length below the shoulder
      point (INFERRED from the insertion at the middle of the humerus), at the relaxed upper-arm radius (flexed girth
      less 8%, INFERRED);
    - a cylinder below; all offset by the sleeve's stack (lapel_net.SLEEVE_OFF).
The armscye is the plane through the shoulder point and the armpit (one scye depth below it, on the arm's inner side),
front and back alike.

The ease: a flat cap can be cut to any edge curve, so the seam's own bend (geodesic curvature) costs nothing; what flat
cloth cannot do is the surface's Gaussian curvature. By Gauss-Bonnet, a row at distance d from the seam is shorter on
the surface than on the flat by  dL(d) = int over the strip [0, d] of (d - t) K dA,  so the cap's edge carries that much
too much and must be eased in. On a ball of radius R this is d^2 / (2 R^2): 12.6% at d = 3 cm on a 6 cm ball, which is
the tailor's 1/8 in per inch over the crown (Threads). On the cone and the cylinder K = 0: no ease, as tailors find
under the arm. The excess is reported per 2 cm of armhole for rows d = 2, 3, 4 cm and sorted into the same bands as
sleeve_cap_gauge.py. Anything a pattern adds beyond this curvature need is designed fullness: pleats, gathers, a puff.

python3 ideal_shoulder.py OUT
"""
import json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lapel_net as LN                                     # noqa: E402
import codesign_spectral as CS                             # noqa: E402

BIACROMIAL = 0.374            # MEASURED on her mesh (half shoulder 18.7 cm)
Z_SP = -0.147                 # MEASURED: the shoulder point's height
ANSUR = dict(bideltoid=1.233, biceps_flexed=0.836, scye_depth=0.263, shoulder_elbow=0.915, chest_breadth=0.737,
             chest_depth=0.677)   # MEASURED (ANSUR II women, ratios to biacromial breadth)
SLOPE_DEG = 20.0              # INFERRED: the shoulder's slope from the neck to the shoulder point
FOLD_K = 0.02                 # INFERRED: the axillary folds' blend radius (smooth union of arm and trunk)
GRID = 0.002
RELAXED = 0.92                # INFERRED: relaxed upper arm = flexed less 8%
INSERTION = 0.45              # INFERRED: deltoid insertion at 0.45 of the shoulder-elbow length
OFF = LN.SLEEVE_OFF
D_ROWS = (0.02, 0.03, 0.04)
BIN = 0.02
BANDS = [(0.06, 'plain ease (wool set)'), (0.20, 'steamed ease + sleeve head'), (0.50, 'placed pleats or darts'),
         (np.inf, 'gathers or pleats')]


def dims():
    B = BIACROMIAL
    R_D = ANSUR['biceps_flexed'] * B / (2 * math.pi)
    r_a = RELAXED * R_D
    x_axis = -(ANSUR['bideltoid'] * B / 2 - R_D)
    z_c = Z_SP - R_D                                   # the ball's top at the shoulder point's height
    z_ins = Z_SP - INSERTION * ANSUR['shoulder_elbow'] * B
    return dict(R_D=R_D, r_a=r_a, x_axis=x_axis, z_c=z_c, z_ins=z_ins, scye=ANSUR['scye_depth'] * B,
                z_bot=Z_SP - ANSUR['shoulder_elbow'] * B)


def profile(dm, ds=0.0015):
    """(rho, z) along the arm's outline from the ball's top down to the elbow, by arc length, offset by OFF."""
    R, r_a, z_c, z_ins = dm['R_D'], dm['r_a'], dm['z_c'], dm['z_ins']
    # the cone from (r_a, z_ins) tangent to the ball: the tangent point's angle phi from the top
    Px, Pz = r_a, z_ins - z_c
    dist = math.hypot(Px, Pz)
    ang_P = math.atan2(Px, Pz)                          # from +z
    phi_t = ang_P - math.acos(R / dist)                 # tangent point, measured from the top (the near branch)
    pts = []
    for phi in np.arange(0, phi_t, ds / R):
        pts.append((R * math.sin(phi), z_c + R * math.cos(phi), 1.0 / R ** 2))
    T0 = np.array([R * math.sin(phi_t), z_c + R * math.cos(phi_t)])
    L = np.linalg.norm(np.array([r_a, z_ins]) - T0)
    for t in np.arange(0, L, ds):
        q = T0 + (np.array([r_a, z_ins]) - T0) * t / L
        pts.append((q[0], q[1], 0.0))
    for z in np.arange(z_ins, dm['z_bot'], -ds):
        pts.append((r_a, z, 0.0))
    P = np.array(pts)
    # offset by the sleeve stack along the outline's normal (outward)
    tg = np.gradient(P[:, :2], axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]
    nrm = np.stack([-tg[:, 1], tg[:, 0]], 1); nrm *= np.sign(nrm[:, 0])[:, None]
    nrm[0] = (0, 1)
    rho_z = P[:, :2] + OFF * nrm
    rho_z[0, 0] = 0.0
    return rho_z, phi_t


def mesh(dm, n_theta=300):
    rz, _ = profile(dm)
    th = np.linspace(0, 2 * math.pi, n_theta, endpoint=False)      # 0: her lateral side (-x), pi: medial
    X = [np.array([dm['x_axis'], 0.0, rz[0, 1]])]
    for rho, z in rz[1:]:
        for t in th:
            X.append(np.array([dm['x_axis'] - rho * math.cos(t), rho * math.sin(t), z]))
    X = np.array(X)
    F = []
    n = n_theta
    for j in range(n):
        F.append((0, 1 + j, 1 + (j + 1) % n))
    for i in range(len(rz) - 2):
        a = 1 + i * n; b = a + n
        for j in range(n):
            j2 = (j + 1) % n
            F.append((a + j, b + j, b + j2)); F.append((a + j, b + j2, a + j2))
    return X, np.array(F)


def implicit(dm):
    """Signed-distance-like fields of the trunk and the arm (both offset by the sleeve stack), on a 2 mm grid."""
    from matplotlib.path import Path
    from scipy.spatial import cKDTree
    B = BIACROMIAL
    xs = np.arange(-0.28, -0.04, GRID); ys = np.arange(-0.16, 0.16, GRID); zs = np.arange(-0.42, -0.07, GRID)
    Xg, Yg, Zg = np.meshgrid(xs, ys, zs, indexing='ij')
    zA = Z_SP - dm['scye']
    # trunk: an elliptic section, half-width from the chest breadth below the armpit growing to the shoulder point at
    # the shoulder's height (INFERRED: linear), half-depth from the chest depth; capped by the shoulder's slope
    a0, b = ANSUR['chest_breadth'] * B / 2 + OFF, ANSUR['chest_depth'] * B / 2 + OFF
    a = np.where(Zg < zA, a0, a0 + (B / 2 + OFF - a0) * np.clip((Zg - zA) / (Z_SP - zA), 0, 1))
    rr = np.sqrt((Xg / a) ** 2 + (Yg / b) ** 2)
    f_ell = (rr - 1) * np.minimum(a, b)
    ztop = Z_SP + OFF + math.tan(math.radians(SLOPE_DEG)) * (B / 2 - np.abs(Xg))
    f_t = np.maximum(f_ell, Zg - ztop)
    # arm: distance to its outline in the (rho, z) half-plane, negative inside
    rz, _ = profile(dm)
    poly = np.vstack([rz, (rz * [-1, 1])[::-1]])        # mirrored across the axis, so the axis lies inside (on the
                                                      # polygon's edge it tested outside and grew a thin tube there)
    rho = np.hypot(Xg - dm['x_axis'], Yg)
    q = np.stack([rho.ravel(), Zg.ravel()], 1)
    dd, _ = cKDTree(rz).query(q)
    inside = Path(poly).contains_points(q)
    f_a = np.where(inside, -dd, dd).reshape(Xg.shape)
    h = np.clip(FOLD_K - np.abs(f_t - f_a), 0, None) / FOLD_K
    f = np.minimum(f_t, f_a) - h * h * FOLD_K / 4
    return f, f_a - f_t, (xs, ys, zs)


def taubin(v, F, iters=30, lam=0.5, mu=-0.53):
    """Taubin's lambda-mu smoothing (Taubin 1995): takes the marching-cubes staircase (2 mm facets whose angle defects
    alternated +-500 /m2 on a ball of 280) off the surface without shrinking it."""
    import scipy.sparse as sp
    n = len(v)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    deg = np.asarray(A.sum(1)).ravel()
    W = sp.diags(1 / np.maximum(deg, 1)) @ A
    for _ in range(iters):
        v = v + lam * (W @ v - v)
        v = v + mu * (W @ v - v)
    return v


def implicit_mesh(dm):
    from skimage.measure import marching_cubes
    from scipy.interpolate import RegularGridInterpolator
    f, sep, (xs, ys, zs) = implicit(dm)
    v, faces, _, _ = marching_cubes(f, 0.0, spacing=(GRID, GRID, GRID))
    v += np.array([xs[0], ys[0], zs[0]])
    v = taubin(v, faces.astype(np.int64))
    sepv = RegularGridInterpolator((xs, ys, zs), sep, bounds_error=False, fill_value=None)(v)
    return v, faces.astype(np.int64), sepv


def contour_loop(X, F, g):
    """The closed polyline g = 0 on the mesh that runs round the arm: the longest closed chain of crossings."""
    seg = {}
    for tri in F:
        gg = g[tri]
        if (gg > 0).all() or (gg < 0).all():
            continue
        ends = []
        for k in range(3):
            i, j = tri[k], tri[(k + 1) % 3]
            if (g[i] > 0) != (g[j] > 0):
                ends.append((min(i, j), max(i, j)))
        if len(ends) == 2:
            seg.setdefault(ends[0], []).append(ends[1]); seg.setdefault(ends[1], []).append(ends[0])
    def pt(e):
        i, j = e; w = g[i] / (g[i] - g[j]); return X[i] + w * (X[j] - X[i])
    seen, best = set(), []
    for e0 in seg:
        if e0 in seen:
            continue
        seen.add(e0)
        halves = []
        for first in seg[e0][:2]:                      # walk both ways from e0, then join the two halves
            h, prev, cur = [], e0, first
            while cur not in seen:
                seen.add(cur); h.append(cur)
                nx = [e for e in seg[cur] if e != prev]
                if not nx:
                    break
                prev, cur = cur, nx[0]
            halves.append(h)
        chain = (halves[1][::-1] if len(halves) > 1 else []) + [e0] + halves[0]
        if len(chain) > len(best):
            best = chain
    return np.array([pt(e) for e in best])



def seam(X, dm, rz):
    """The armscye: the plane through the shoulder point (on the ball's top) and the armpit (one scye depth down, on
    the arm's inner side), with the front-back direction in it. Returns the ordered loop and the plane."""
    S = np.array([dm['x_axis'], 0.0, rz[0, 1]])
    zA = Z_SP - dm['scye']
    rhoA = float(np.interp(zA, rz[::-1, 1], rz[::-1, 0]))
    A = np.array([dm['x_axis'] + rhoA, 0.0, zA])
    nrm = np.cross(S - A, [0, 1.0, 0]); nrm /= np.linalg.norm(nrm)
    lateral = np.array([dm['x_axis'] - 0.1, 0, zA])
    if nrm @ (lateral - A) > 0:
        nrm = -nrm                                     # g > 0 on the trunk's side, g < 0 on the arm's
    loop = []
    for t in np.linspace(0, 2 * math.pi, 720, endpoint=False):
        d = np.array([-math.cos(t), math.sin(t)])
        best = None
        for k in range(len(rz) - 1):
            p0 = np.array([dm['x_axis'] + rz[k, 0] * d[0], rz[k, 0] * d[1], rz[k, 1]])
            p1 = np.array([dm['x_axis'] + rz[k + 1, 0] * d[0], rz[k + 1, 0] * d[1], rz[k + 1, 1]])
            g0, g1 = nrm @ (p0 - A), nrm @ (p1 - A)
            if (g0 > 0) != (g1 > 0):
                best = p0 + (p1 - p0) * g0 / (g0 - g1)
                break
        if best is not None:
            loop.append(best)
    return np.array(loop), A, nrm


def ease(X, F, loop, A, nrm):
    K = CS.angle_defect(X, F)                          # integral of K over each vertex's area
    R = np.vstack([loop, loop[:1]])
    Pk, Fk, phi, s_ext, _, sq, Rq, sr, src, t = LN.geodesic_field(X, F, R, A, 0.12)
    from scipy.spatial import cKDTree
    _, back = cKDTree(X).query(Pk)
    Kk = K[back]
    arm = (Pk - A) @ nrm < 0
    edges = np.arange(0, sr[-1] + 1e-9, BIN)
    if edges[-1] < sr[-1] - 1e-6:
        edges = np.append(edges, sr[-1])
    bins = np.clip(np.searchsorted(edges, s_ext) - 1, 0, len(edges) - 2)
    out = {}
    for d in D_ROWS:
        w = np.where(arm & (phi <= d), (d - phi) * Kk, 0.0)
        out['%.0f' % (d * 100)] = (np.bincount(bins, w, len(edges) - 1) / np.diff(edges)).tolist()
    mid = 0.5 * (edges[:-1] + edges[1:])
    at = np.array([Rq[int(np.argmin(np.abs(sq - m)))] for m in mid])
    return dict(seam_cm=sr[-1] * 100, s_cm=(mid * 100).tolist(), at_cm=(at * 100).round(1).tolist(), excess_by_row=out,
                phi_err_mm=float(np.abs(phi[src]).max() * 1000))


def close_at(X, F, loop, zA, n=40):
    import fishnet as FN
    up = loop[:, 2] >= zA
    k = np.where(up & ~np.roll(up, 1))[0]          # first point of each run above zA
    i0 = int(k[0]); L = np.roll(loop, -i0, axis=0); upL = L[:, 2] >= zA
    j = int(np.argmin(upL)) if (~upL).any() else len(L)
    top = L[:j]
    a, b = top[-1], top[0]
    surf = FN.Surface(X, F)
    bridge = np.array([surf.project(a + (b - a) * t)[0] for t in np.linspace(0, 1, n)[1:-1]])
    return np.vstack([top, bridge])


def ease_sep(X, F, loop, sep):
    K = CS.angle_defect(X, F)
    R = np.vstack([loop, loop[:1]])
    Pk, Fk, phi, s_ext, _, sq, Rq, sr, src, t = LN.geodesic_field(X, F, R, R.mean(0), 0.12)
    from scipy.spatial import cKDTree
    _, back = cKDTree(X).query(Pk)
    Kk, arm = K[back], sep[back] < 0
    top = int(np.argmax(Rq[:, 2]))                     # start the bins at the seam's top (the shoulder point)
    s0 = (s_ext - sq[top]) % sr[-1]
    edges = np.arange(0, sr[-1] + 1e-9, BIN)
    if edges[-1] < sr[-1] - 1e-6:
        edges = np.append(edges, sr[-1])
    bins = np.clip(np.searchsorted(edges, s0) - 1, 0, len(edges) - 2)
    out = {}
    for d in D_ROWS:
        w = np.where(arm & (phi <= d), (d - phi) * Kk, 0.0)
        out['%.0f' % (d * 100)] = (np.bincount(bins, w, len(edges) - 1) / np.diff(edges)).tolist()
    mid = 0.5 * (edges[:-1] + edges[1:])
    sq0 = (sq - sq[top]) % sr[-1]
    at = np.array([Rq[int(np.argmin(np.abs(sq0 - m)))] for m in mid])
    return dict(seam_cm=sr[-1] * 100, s_cm=(mid * 100).tolist(), at_cm=(at * 100).round(1).tolist(), excess_by_row=out,
                phi_err_mm=float(np.abs(phi[src]).max() * 1000))


def sphere_check():
    """A plane cut on a lone ball: the strip lies wholly on it, so the excess must be d^2 / (2 R^2)."""
    dm = dict(R_D=0.06, r_a=0.0599, x_axis=0.0, z_c=0.0, z_ins=-0.0001, scye=0.0, z_bot=-0.0002)
    rz = np.array([(0.06 * math.sin(p), 0.06 * math.cos(p)) for p in np.arange(0, math.pi - 1e-3, 0.0015 / 0.06)])
    n = 300
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    X = [np.array([0, 0, 0.06])] + [np.array([-r * math.cos(t), r * math.sin(t), z]) for r, z in rz[1:] for t in th]
    X = np.array(X)
    F = [(0, 1 + j, 1 + (j + 1) % n) for j in range(n)]
    for i in range(len(rz) - 2):
        a = 1 + i * n; b = a + n
        for j in range(n):
            j2 = (j + 1) % n
            F += [(a + j, b + j, b + j2), (a + j, b + j2, a + j2)]
    F = np.array(F)
    zc = 0.03                                          # the seam: the circle at z = 3 cm
    loop = np.array([[-math.sqrt(0.06 ** 2 - zc ** 2) * math.cos(t), math.sqrt(0.06 ** 2 - zc ** 2) * math.sin(t), zc]
                     for t in np.linspace(0, 2 * math.pi, 720, endpoint=False)])
    r = ease(X, F, loop, np.array([0, 0, zc]), np.array([0, 0, 1.0]))
    got = {k: float(np.mean(v)) for k, v in r['excess_by_row'].items()}
    exact = {'%.0f' % (d * 100): d * d / (2 * 0.06 ** 2) for d in D_ROWS}
    return dict(got=got, exact=exact)


def mc_ball_check():
    """The same pipeline on an implicit ball (radius 6 cm, marching cubes on the 2 mm grid, Taubin), cut by the plane
    z = 3 cm: the excess must be d^2 / (2 R^2)."""
    from skimage.measure import marching_cubes
    g = np.arange(-0.07, 0.07, GRID)
    Xg, Yg, Zg = np.meshgrid(g, g, g, indexing='ij')
    f = np.sqrt(Xg ** 2 + Yg ** 2 + Zg ** 2) - 0.06
    v, F, _, _ = marching_cubes(f, 0.0, spacing=(GRID,) * 3)
    v += g[0]; F = F.astype(np.int64); v = taubin(v, F)
    rc = math.sqrt(0.06 ** 2 - 0.03 ** 2)
    loop = np.array([[rc * math.cos(t), rc * math.sin(t), 0.03] for t in np.linspace(0, 2 * math.pi, 720, endpoint=False)])
    r = ease_sep(v, F, loop, v[:, 2] - 0.03)
    return dict(got={k: float(np.mean(x)) for k, x in r['excess_by_row'].items()},
                exact={'%.0f' % (d * 100): d * d / (2 * 0.06 ** 2) for d in D_ROWS})


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    chk = dict(lone_ball=sphere_check(), marching_cubes_ball=mc_ball_check())
    dm = dims()
    rz, phi_t = profile(dm)
    X, F, sep = implicit_mesh(dm)
    # the armscye: where the arm meets the trunk (the two fields equal), with no parameter of its own
    loop = contour_loop(X, F, sep)
    # the hanging arm touches her side below the armpit, so the meeting line runs on down the contact; the armscye
    # crosses under the arm at the axilla instead (one scye depth below the shoulder point, ANSUR II): keep the line
    # above that height and close it across the pit on the surface
    zA = Z_SP - dm['scye']
    loop = close_at(X, F, loop, zA)
    A = loop[int(np.argmin(loop[:, 2]))]
    r = ease_sep(X, F, loop, sep)
    ex = np.array(r['excess_by_row']['3'])
    r['band_at_3cm'] = [next(n for lim, n in BANDS if e <= lim) for e in ex]
    r.update(dims_cm={k: v * 100 for k, v in dm.items()}, sleeve_off_mm=OFF * 1000, sphere_check=chk,
             ball_K_per_m2=1 / (dm['R_D'] + OFF) ** 2,
             flags='ratios MEASURED (ANSUR II women); R_D from flexed biceps, relaxed -8%, insertion 0.45 INFERRED; '
                   'EXPERIMENTAL')
    json.dump(r, open(os.path.join(out, 'ideal_shoulder.json'), 'w'), indent=1)
    draw(X, loop, rz, dm, r, out)
    print(json.dumps({k: r[k] for k in ('seam_cm', 'dims_cm', 'sphere_check', 'phi_err_mm')}, indent=1))
    for s, e2, e3, e4, b, at in zip(r['s_cm'], *[r['excess_by_row'][k] for k in ('2', '3', '4')], r['band_at_3cm'], r['at_cm']):
        print('%5.1f cm  d2 %+5.1f%%  d3 %+5.1f%%  d4 %+5.1f%%  %-28s at %s' % (s, e2 * 100, e3 * 100, e4 * 100, b, at))


def draw(X, loop, rz, dm, r, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    a = ax[0]
    a.plot(dm['x_axis'] * 100 - rz[:, 0] * 100, rz[:, 1] * 100, 'k'); a.plot(dm['x_axis'] * 100 + rz[:, 0] * 100, rz[:, 1] * 100, 'k')
    a.plot(loop[:, 0] * 100, loop[:, 2] * 100, c='#c0392b', lw=2, label='armscye (seam)')
    a.axvline(-BIACROMIAL * 50, c='0.6', ls=':', label='shoulder point (her acromion)')
    a.axvline(-ANSUR['bideltoid'] * BIACROMIAL * 50, c='#1b7f3b', ls=':', label='half bideltoid (ANSUR II)')
    a.set_aspect('equal'); a.legend(fontsize=8); a.set_title('ideal shoulder, front view (x, z cm)')
    a = ax[1]
    cols = ['#2e86c1', '#1b7f3b', '#d68910', '#c0392b']; names = [n for _, n in BANDS]
    at = np.array(r['at_cm'])
    a.plot(loop[:, 1] * 100, loop[:, 2] * 100, c='k', lw=1)
    for (y, z), b in zip(at[:, 1:], r['band_at_3cm']):
        a.scatter(y, z, s=120, c=cols[names.index(b)], zorder=3)
    for k, n in enumerate(names):
        a.scatter([], [], c=cols[k], label=n)
    a.set_aspect('equal'); a.legend(fontsize=8); a.set_title('armscye from the side (y, z cm), band at row 3 cm')
    a = ax[2]
    s = np.array(r['s_cm'])
    for k, e in r['excess_by_row'].items():
        a.plot(s, np.array(e) * 100, label='row %s cm below the seam' % k)
    for lim, c in zip((6, 20, 50), cols[1:]):
        a.axhline(lim, c=c, ls='--', lw=0.8)
    a.set_xlabel('along the armscye from the shoulder point (cm)'); a.set_ylabel('cap edge excess the cloth must take (%)')
    a.set_title('ease from the shoulder\'s curvature, per 2 cm of seam'); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'ideal_shoulder.png'), dpi=90)


if __name__ == '__main__':
    main()
