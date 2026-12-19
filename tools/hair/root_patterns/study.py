"""Root patterns and guide compression: a study (John 2026-12-18).

Two questions:
  1. Roots. So far every groom has had one straight part over one crown whorl. How do other root patterns (an S-curve
     or zigzag part, a side part, a double crown, a frontal cowlick, uneven roots) shape the settled hair?
  2. Compression. Which few guides carry most of a settle, so a style can be tested on a few guides and the rest
     interpolated? Seen as compression (encode the settle in K guides) and decompression (interpolation).

    python3 tools/hair/root_patterns/study.py HEAD.json.gz OUT [--cache DIR] [--patterns a,b] [--quick]

HEAD is the mannequin head export (head-blender.json.gz: head points, the body table comes from tools/mannequin).
Writes OUT/fields.png (root fields with their critical points), OUT/settle.png (the settled guides, four views),
OUT/lift.png (height off the skin 20 mm along each hair, the root settle's signature), OUT/compress.png and
OUT/study.json (every number).

Model of a root pattern (docs/hair/root-patterns-and-guide-compression.md has the sources):
  - The growth field is a tangent direction field on the scalp, written in a polar chart round the top of the head as
    an angle theta(z) = sum_k n_k arg(z - c_k) + spin_k exp(-|z - c_k|^2 / r_k^2) (+ the temples, the frontal lean).
    Each c_k is a critical point of index n_k: +1 a whorl (a focus in flow terms), -1 a saddle. Far from them the
    field points away from the crown (index sum +1 on the scalp's edge), so every extra whorl must come with a saddle
    (Poincare-Hopf; Tobak & Peake 1982 for the same rule on surface flows).
  - A part is a style, not growth: a curve in the chart, with the hair either side combed away from it. The comb
    field flips across the curve: a separation line.
  - Each guide leaves its follicle at its exit angle (scalp_field.py, sourced) and turns toward the comb no tighter
    than the brush radius (standard_profile TURN_R_MM, 19 mm). Where comb and growth disagree the hair has to turn
    through the air, so it stands up: that lift is a result, not an input. Then it is laid down the head and hung
    with hang_rods (gravity, bending, head and body contact, the hair's fill), the first 20-45 mm held as a set
    (Iben et al. 2019, as standard_profile).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '../../solvers/hair'))
sys.path.insert(0, os.path.join(HERE, '../../mannequin'))
import scalp_field as SF  # noqa: E402
import stage_cache as SC  # noqa: E402
import hang_rods as HR  # noqa: E402

MM = SF.MM
GUIDE_MM = 6.5            # TOOL: guide spacing for the study (house standard 4.6 mm; 6.5 halves the count, ~1,300)
LENGTH_MM = 200.0         # STYLE: chin to shoulder length for every pattern
STEP_MM = 4.0             # TOOL: walk and rod step
TURN_R_MM = 19.0          # standard_profile TURN_R_MM (EXPERIMENTAL there): a 1.5 in round brush, the tightest comb turn
HANG_NZ = 0.25            # DRAFT: the walk leaves the skin and hangs where the skin faces this far down
LIE_IN = 0.35             # DRAFT: the comb's pull toward the skin (the hand lays the hair down)
SET_MM = (20.0, 45.0)     # Iben et al. 2019 via standard_profile SOLVE_SET_MM: the set holds 20 mm, gone by 45
SET_W = 0.3               # standard_profile SOLVE_SET_W
PASSES = 900              # TOOL: hang passes (loose_hang uses 800; at 500 the last pass still moved 0.14-0.29 mm)
HAIRS = 76462             # scalp_field total for this head (ranger-foundations)
R_SKULL_MM = 0.42 * SF.HH_MM   # mean skull radius for the chart's mm (the creator head's top radius ~0.42 HH)

# frontal lean and temples, as scalp_field (the same sources; the lean is fixed at its solved value instead of solved
# again for every pattern)
LEAN_DEG = -12.0          # scalp_field solves ~ -11 to -13 deg so the hairline skews 22.2 deg [K25]
WHORL = dict(c=(-15.0, 45.0), spin=-90.0, r=20.0)   # [SDK08] right of the midline, clockwise; offset/radius EXPERIMENTAL
# The vertex site is 240 mm along the midline from the glabella [LS20]; on this head that is ~45 mm behind the top.


def chart(P):
    """Polar chart round the top of the head: z = arc length from the top (mm) in the direction of (x, y)."""
    q = P - SF.CENTRE
    U = q / np.linalg.norm(q, axis=1, keepdims=True)
    a = np.arccos(np.clip(U[:, 2], -1, 1))
    h = np.hypot(U[:, 0], U[:, 1]) + 1e-12
    return a * R_SKULL_MM * U[:, 0] / h, a * R_SKULL_MM * U[:, 1] / h


def frame(P, N):
    """Tangent directions at P matching the chart's radial and azimuthal axes (t_r away from the top, t_b = N x t_r)."""
    q = P - SF.CENTRE
    v = q - np.array([0, 0, 1.0]) * np.linalg.norm(q, axis=1, keepdims=True)    # away from the top point
    v = v - (v * N).sum(1, keepdims=True) * N
    tr = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    return tr, np.cross(N, tr)


def to3d(P, N, ang):
    """A chart angle (0 = +x, counterclockwise seen from above) at P as a 3D unit tangent."""
    x, y = chart(P)
    beta = np.arctan2(y, x)
    tr, tb = frame(P, N)
    rel = ang - beta
    v = np.cos(rel)[:, None] * tr + np.sin(rel)[:, None] * tb
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# ------------------------------------------------------------------------------------------------ the patterns
def _noise(x, y, corr_mm, seed, n=48):
    """A smooth Gaussian random field (random Fourier features, correlation length corr_mm), unit variance."""
    r = np.random.default_rng(seed)
    k = r.normal(size=(n, 2)) / corr_mm
    ph = r.uniform(0, 2 * np.pi, n)
    return np.sqrt(2.0 / n) * np.cos(np.c_[x, y] @ k.T + ph).sum(1)


PATTERNS = {
    # name: critical points (x, y mm, index, spin deg, radius mm), part (kind, x0, amp, wavelength), extras
    'straight':  dict(crit=[(*WHORL['c'], 1, WHORL['spin'], WHORL['r'])], part=('line', 0.0, 0.0, 1.0)),
    's_curve':   dict(crit=[(*WHORL['c'], 1, WHORL['spin'], WHORL['r'])], part=('sine', 0.0, 9.0, 110.0)),
    'zigzag':    dict(crit=[(*WHORL['c'], 1, WHORL['spin'], WHORL['r'])], part=('zigzag', 0.0, 8.0, 36.0)),
    'side':      dict(crit=[(*WHORL['c'], 1, WHORL['spin'], WHORL['r'])], part=('line', -40.0, 0.0, 1.0)),
    'double':    dict(crit=[(-22.0, 38.0, 1, -90.0, 18.0), (20.0, 62.0, 1, 90.0, 18.0), (-1.0, 50.0, -1, 0.0, 1.0)],
                      part=('line', 0.0, 0.0, 1.0)),
    'cowlick':   dict(crit=[(*WHORL['c'], 1, WHORL['spin'], WHORL['r']), (-22.0, -88.0, 1, -60.0, 12.0),
                            (-20.0, -62.0, -1, 0.0, 1.0)], part=('line', 0.0, 0.0, 1.0)),
    # the curtain whorl (John 2026-12-18: "Looks like another whorl is required", on the bare spot where the part
    # meets the curtain section's apex): a second parietal whorl at the spot's measured centre (chart (0, -14) mm,
    # curly_roots/curtain.py bare-cell centroids), turning against the crown whorl (mixed rotation is the common
    # double-whorl pair: 71% of pairs, PMC7362971), with a saddle midway as 'double' has (two +1 whorls need a -1
    # between them, Poincare-Hopf). Radius 18 mm as 'double' (EXPERIMENTAL).
    'curtain_whorl': dict(crit=[(*WHORL['c'], 1, WHORL['spin'], WHORL['r']), (0.0, -14.0, 1, 90.0, 18.0),
                                (-7.5, 15.5, -1, 0.0, 1.0)], part=('line', 0.0, 0.0, 1.0),
                          comb_whorls=[(0.0, -14.0, 18.0)]),
    # a middle part swept to the sides (thick waves round 21, John 2026-12-19 "keep working" on giving the field its part):
    # in 'straight' the comb hands from "away from the part" to "down" within PART_REACH_MM, and on the frontal scalp down
    # runs over the forehead, so 52 hairline locks fell across the face once the roots followed the field. A stylist
    # combs each side of a middle part away from it as far as the temple; front_sweep holds the away direction over the
    # frontal scalp (|angle round the head| under FRONT_SWEEP_RAD[0], handing to down by [1]).
    'middle_sweep': dict(crit=[(*WHORL['c'], 1, WHORL['spin'], WHORL['r'])], part=('line', 0.0, 0.0, 1.0), front_sweep=True),
    'uneven':    dict(crit=[(*WHORL['c'], 1, WHORL['spin'], WHORL['r'])], part=('line', 0.0, 0.0, 1.0),
                      noise=dict(ang_deg=18.0, corr_mm=12.0, dens=0.25, exit_deg=6.0, seed=3)),
}
PART_FRONT_Y, PART_END_Y = -130.0, 20.0     # chart mm: the part from the front hairline to just before the crown
FRONT_SWEEP_RAD = (0.9, 1.3)                # DRAFT: the frontal scalp to the temple (52 to 75 deg round the head)
PART_REACH_MM = 45.0                        # DRAFT: the comb pushes away from the part this far, then hands to the fall


def part_x(kind, x0, amp, lam, y):
    if kind == 'sine':
        return x0 + amp * np.sin(2 * np.pi * (y - PART_FRONT_Y) / lam)
    if kind == 'zigzag':
        t = (y - PART_FRONT_Y) / lam
        return x0 + amp * (4 * np.abs(t - np.floor(t + 0.5)) - 1)
    return x0 + 0 * y


def growth(P, N, pat):
    """The growth direction (3D tangent) at scalp points P: critical points in the chart, the frontal lean, the
    temples (scalp_field's construction), and for 'uneven' a smooth random turn."""
    x, y = chart(P)
    z = x + 1j * y
    ang = np.zeros(len(P))
    for cx, cy, idx, spin, r in pat['crit']:
        d = z - (cx + 1j * cy)
        ang += idx * np.angle(d) + np.radians(spin) * np.exp(-np.abs(d) ** 2 / r ** 2)
    if 'noise' in pat:
        nz = pat['noise']
        ang += np.radians(nz['ang_deg']) * _noise(x, y, nz['corr_mm'], nz['seed'])
    v = to3d(P, N, ang)
    # the frontal lean (scalp_field 4) and the temples (scalp_field 3)
    th = SF.theta(P); a = np.abs(th)
    wc = np.array(pat['crit'][0][:2])
    dist = np.hypot(x - wc[0], y - wc[1])
    front_w = (1 - SF.sm(0.5, 1.1, a)) * SF.sm(0.6, 0.8, P[:, 2]) * SF.sm(20, 60, dist)
    rot = np.radians(LEAN_DEG) * front_w
    v = np.cos(rot)[:, None] * v + np.sin(rot)[:, None] * np.cross(N, v)
    down = np.tile([0, 0, -1.0], (len(P), 1)); down -= (down * N).sum(1, keepdims=True) * N
    back = np.tile([0, 1.0, 0], (len(P), 1)); back -= (back * N).sum(1, keepdims=True) * N
    tw = SF.sm(0.7, 1.05, a) * (1 - SF.sm(1.5, 2.0, a)) * (1 - SF.sm(0.70, 0.85, P[:, 2]))
    temple = SF.unit(np.cos(np.radians(30)) * SF.unit(down) + np.sin(np.radians(30)) * SF.unit(back))
    v = SF.unit(v * (1 - tw)[:, None] + temple * tw[:, None])
    return v


def comb(P, N, pat, g):
    """The comb's direction at P (3D tangent) and the side of the part (+1 / -1, 0 outside the part's zone). Within
    reach of the part: away from it (the curve's normal), handing over to straight down the head; behind the part's
    end: the hair's own growth (no part, it falls as it grows) brushed back; elsewhere straight down."""
    x, y = chart(P)
    kind, x0, amp, lam = pat['part']
    yc = np.clip(y, PART_FRONT_Y, PART_END_Y)
    xp = part_x(kind, x0, amp, lam, yc)
    dy = 0.5
    slope = (part_x(kind, x0, amp, lam, yc + dy) - part_x(kind, x0, amp, lam, yc - dy)) / (2 * dy)
    side = np.where(x >= xp, 1.0, -1.0)
    nrm = np.c_[np.ones_like(x), -slope]; nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    ang_away = np.arctan2(side * nrm[:, 1], side * nrm[:, 0])
    away = to3d(P, N, ang_away)
    down = np.tile([0, 0, -1.0], (len(P), 1)); down -= (down * N).sum(1, keepdims=True) * N
    down = SF.unit(down + 1e-9)
    w = np.exp(-(np.abs(x - xp) / PART_REACH_MM) ** 2)
    if pat.get('front_sweep'):
        w = np.maximum(w, 1 - SF.sm(*FRONT_SWEEP_RAD, np.abs(SF.theta(P))))
    inzone = 1 - SF.sm(PART_END_Y - 5, PART_END_Y + 25, y)
    c = SF.unit(away * (w * inzone)[:, None] + down * (1 - w * inzone)[:, None] + 1e-9)
    # behind the crown: brushed back and down (standard_profile BACK_PUSH), with the growth's own swirl near the whorl
    back = np.tile([0, 1.0, 0], (len(P), 1)); back -= (back * N).sum(1, keepdims=True) * N
    bk = SF.unit(0.6 * SF.unit(back + 1e-9) + down)
    c = SF.unit(c * inzone[:, None] + SF.unit(0.5 * g + bk) * (1 - inzone)[:, None])
    # a whorl inside the part's zone (pattern key 'comb_whorls': (x, y, r) mm): within r the hair lies the way it grows
    # round the whorl instead of being combed off the part, so the whorl's spiral covers the scalp at its centre
    for cx, cy, r in pat.get('comb_whorls', ()):
        ww = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / r ** 2)[:, None]
        c = SF.unit(c * (1 - ww) + g * ww + 1e-9)
    return c, side * (inzone > 0.5)


# ------------------------------------------------------------------------------------------------ stages
def stage_scalp(head):
    surf = SF.Surface(SF.load_head(head))
    F = SF.build(surf, n=30000)
    F['area'] = SF.point_area(F)
    for k in ('landmarks', 'knots'):
        F.pop(k)
    return F


def stage_roots(F):
    """Roots by dart throwing, GUIDE_MM apart scaled by density (the same hair share per guide), as standard_profile."""
    from scipy.spatial import cKDTree
    m = np.where(F['mask'] & (F['density'] > 20))[0]
    order = m[np.argsort(SC.unit_hash(SC.point_keys(F['P'][m]), 7))]
    rad = GUIDE_MM * MM * np.sqrt(154.0 / np.maximum(F['density'], 40))
    keep = []
    pts = np.zeros((0, 3))
    tree = None
    for i in order:
        p = F['P'][i]
        if tree is not None and tree.query_ball_point(p, rad[i] * 0.9):
            continue
        tail = pts[(len(pts) // 256) * 256:]
        if len(tail) and (np.linalg.norm(tail - p, axis=1) < rad[i] * 0.9).any():
            continue
        keep.append(i); pts = np.vstack([pts, p])
        if len(pts) % 256 == 0:
            tree = cKDTree(pts)
    keep = np.array(keep)
    return dict(P=F['P'][keep], N=F['N'][keep], exit=F['exit_deg'][keep], dens=F['density'][keep])


def stage_walk(head, R, pat):
    """Each guide drawn: out of the follicle at its exit angle, turned toward the comb at most 1/TURN_R_MM a mm,
    laid toward the skin, then hanging once the skin faces down. Returns the start lines [S, N, 3] and the lift
    signature (height off the skin at 10 / 20 / 40 mm) of the drawn lines."""
    surf = SF.Surface(SF.load_head(head))
    P0, N0 = R['P'], R['N']
    g0 = growth(P0, N0, pat)
    ex = R['exit'].copy()
    if 'noise' in pat:
        x, y = chart(P0)
        ex = np.clip(ex + pat['noise']['exit_deg'] * _noise(x, y, pat['noise']['corr_mm'], pat['noise']['seed'] + 7), 5, 60)
    e = np.radians(ex)[:, None]
    d = SF.unit(np.cos(e) * g0 + np.sin(e) * N0)
    S = len(P0); n = int(LENGTH_MM / STEP_MM) + 1
    X = np.zeros((S, n, 3)); X[:, 0] = P0
    p = P0.copy(); hang = np.zeros(S, bool)
    step = STEP_MM * MM
    turn = STEP_MM / TURN_R_MM
    for k in range(1, n):
        U = SF.unit(p - SF.CENTRE)
        sp = surf.point(U); sn = surf.normals(U)
        hang |= (sn[:, 2] < -HANG_NZ + 0.5 * HANG_NZ) & (p[:, 2] < 0.75)
        g = growth(sp, sn, pat)
        c, _ = comb(sp, sn, pat, g)
        tgt = SF.unit(c - LIE_IN * sn)
        tgt[hang] = [0, 0, -1.0]
        # turn d toward tgt by at most `turn` radians (along the great circle: from a lifted exit it goes over the top)
        cosw = np.clip((d * tgt).sum(1), -1, 1); w = np.arccos(cosw)
        t = np.minimum(1.0, turn / np.maximum(w, 1e-9))[:, None]
        sw = np.sin(w)[:, None]
        big = w > 1e-6
        dn = d.copy()
        dn[big] = (np.sin((1 - t[big]) * w[big, None]) * d[big] + np.sin(t[big] * w[big, None]) * tgt[big]) / sw[big]
        d = SF.unit(dn)
        p = p + d * step
        # never inside the skin (head above the neck): out along the radius to 1 mm
        hd = p[:, 2] > 0.2
        dep = np.zeros(S); dep[hd] = surf.depth(p[hd])
        bad = dep > -1.0 * MM
        if bad.any():
            v = SF.unit(p[bad] - SF.CENTRE)
            p[bad] = p[bad] + v * (dep[bad] + 1.0 * MM)[:, None]
        X[:, k] = p
    return X


def stage_sdf(head):
    import loose_hang as LH
    import mannequin as MQ
    surf = SF.Surface(SF.load_head(head))
    body = MQ.body_table()
    return HR.body_field(lambda Q: (surf.depth(Q) > 0) | LH.body_inside(body, Q), (-0.75, -0.75, -0.75),
                         (0.75, 0.8, 1.2), 3.0 * MM)


def hang(X0, sdf, hpg):
    S, N, _ = X0.shape
    arc = np.arange(N)[None] * STEP_MM * np.ones((S, 1))
    wset = (1 - SF.sm(SET_MM[0], SET_MM[1], arc))
    d0 = HR._sample(sdf, X0.reshape(-1, 3))[0].reshape(S, N)
    wset = wset * (d0 > 0)
    fill = 0.165 * HR.HAIR_AREA_MM2 / (np.pi * 0.04 ** 2)       # standard_profile: PACKING in hang_rods' units
    X, rep = HR.solve(X0, np.full(S, N), sdf, STEP_MM * MM, hairs=np.asarray(hpg, float), rest=X0, passes=PASSES,
                      gravity=0.05, bend=0.6, bend_tip=0.1, clear=1.5 * MM, friction=0.6, fill_rest=fill,
                      fill_voxel=5.0 * MM, mm=MM, styled=(X0, wset * SET_W), floor=(np.maximum(d0, 0) * wset, 1.0),
                      final_lengths=3)
    return X, rep


def lift_of(head, X):
    """Height off the skin (mm) at 10, 20 and 40 mm along each hair."""
    surf = SF.Surface(SF.load_head(head))
    out = []
    for s in (10, 20, 40):
        k = int(round(s / STEP_MM))
        out.append(-surf.depth(X[:, k]) / MM)
    return np.array(out).T


# ------------------------------------------------------------------------------------------------ compression
def strand_signal(X, near_mm=None):
    """Each strand as one vector: its nodes relative to its root (HH -> mm)."""
    Y = (X - X[:, :1]) / MM
    if near_mm:
        Y = Y[:, :int(near_mm / STEP_MM) + 1]
    return Y.reshape(len(X), -1)


def graph(P, k=10, prior=None, tau=None, cut=None):
    """Weighted kNN graph on the roots (Gaussian in distance). prior: a per-root feature known before any solve (the
    drawn lines' first 40 mm), edges between unlike roots weakened by exp(-|f_i - f_j|^2 / tau^2): the part and the
    whorl become cuts. cut: labels; edges between different nonzero labels dropped (an explicit part)."""
    from scipy.spatial import cKDTree
    import scipy.sparse as sp
    d, j = cKDTree(P).query(P, k + 1)
    i = np.repeat(np.arange(len(P)), k); j = j[:, 1:].ravel(); d = d[:, 1:].ravel()
    sig = np.median(d)
    w = np.exp(-(d / sig) ** 2)
    if prior is not None:
        w *= np.exp(-((prior[i] - prior[j]) ** 2).sum(1) / tau ** 2)
    if cut is not None:
        w *= ~((cut[i] * cut[j]) < 0)
    W = sp.coo_matrix((w, (i, j)), shape=(len(P),) * 2).tocsr()
    W = W.maximum(W.T)
    L = sp.diags(np.asarray(W.sum(1)).ravel()) - W
    return W, L.toarray()


def eig(L, m):
    vals, V = np.linalg.eigh(L)
    return vals[:m], V[:, :m]


def err_mm(Yt, Yr, nodes=3):
    """Mean node distance per strand (mm)."""
    D = np.linalg.norm((Yt - Yr).reshape(len(Yt), -1, nodes), axis=2)
    return D.mean(1)


MIRROR_MM = 10.0          # DRAFT: guides picked within this of the part bring their mirror across it


def mirror_partner(P, pat, i, taken):
    """the root nearest to root i reflected across the pattern's part line (in the chart), on the part's other side,
    or None when i is far from the part or past its ends"""
    x, y = chart(P)
    kind, x0, amp, lam = pat['part']
    xp = part_x(kind, x0, amp, lam, y)
    d = x - xp
    if not (PART_FRONT_Y <= y[i] <= PART_END_Y) or abs(d[i]) > MIRROR_MM:
        return None
    tx, ty = xp[i] - d[i], y[i]
    other = np.where((np.sign(d) == -np.sign(d[i])) & ~taken)[0]
    if not len(other):
        return None
    return int(other[np.argmin((x[other] - tx) ** 2 + (y[other] - ty) ** 2)])


def select(method, K, P, V=None, Y=None, seed=0, pat=None):
    if method == 'random':
        return np.random.default_rng(seed).choice(len(P), K, replace=False)
    if method == 'fps':                                                  # farthest point sampling
        sel = [int(np.argmin(P[:, 2] * -1))]
        dmin = np.linalg.norm(P - P[sel[0]], axis=1)
        for _ in range(K - 1):
            i = int(np.argmax(dmin)); sel.append(i)
            dmin = np.minimum(dmin, np.linalg.norm(P - P[i], axis=1))
        return np.array(sel)
    import scipy.linalg as sl
    if method == 'graph_qr':                                             # pivoted QR on the first K graph modes
        _, _, piv = sl.qr(V[:, :K].T, pivoting=True, mode='economic')    # (Chen 2015's E-optimal greedy, QDEIM form)
        return piv[:K]
    if method == 'graph_qr_mirror':
        # QR pivots in order; a pivot near the part brings its mirror across it, so the part is the boundary between
        # the two sides' guide cells (seeds mirrored across a surface make it a Voronoi face: VoroCrust, Abdelkader
        # et al. 2020) instead of a sawtooth of alternating guides
        _, _, piv = sl.qr(V[:, :K].T, pivoting=True, mode='economic')
        _, _, piv2 = sl.qr(V[:, :min(V.shape[1], 2 * K)].T, pivoting=True, mode='economic')
        taken = np.zeros(len(P), bool); sel = []
        for i in list(piv) + [j for j in piv2 if j not in set(piv)]:
            if len(sel) >= K:
                break
            if taken[i]:
                continue
            taken[i] = True; sel.append(int(i))
            j = mirror_partner(P, pat, i, taken) if pat is not None else None
            if j is not None and len(sel) < K:
                taken[j] = True; sel.append(j)
        return np.array(sel[:K])
    if method == 'pod_qr':                                               # oracle: QR on the settle's own POD modes
        Yc = Y - Y.mean(0)
        U, s, _ = np.linalg.svd(Yc, full_matrices=False)
        _, _, piv = sl.qr(U[:, :K].T, pivoting=True, mode='economic')    # (Manohar et al. 2018)
        return piv[:K]
    raise ValueError(method)


def part_side(P, pat):
    """+1 / -1 either side of the pattern's part within its reach, 0 elsewhere"""
    x, y = chart(P)
    kind, x0, amp, lam = pat['part']
    d = x - part_x(kind, x0, amp, lam, y)
    return np.where((y >= PART_FRONT_Y) & (y <= PART_END_Y) & (np.abs(d) < PART_REACH_MM), np.sign(d), 0).astype(int)


def reconstruct(method, sel, Ysel, P, L=None, V=None, K=None, side=None):
    """The whole settle from the guides' strands: idw (3 nearest guides, 1/d^2: the usual child interpolation),
    harmonic (the graph's smoothest fill, guides fixed: solve L_uu Y_u = -L_ul Y_l), bandlimit (least squares on
    the first K graph modes)."""
    n = len(P)
    if method == 'idw' and side is not None:     # the children's rule with a part: blend only own-side guides
        from scipy.spatial import cKDTree
        out = np.zeros((n, Ysel.shape[1])); ss = side[sel]
        for sv in (-1, 0, 1):
            ci = np.where(side == sv)[0]
            gi = np.where((ss == sv) | (ss == 0))[0] if sv != 0 else np.arange(len(sel))
            if not len(ci):
                continue
            d, j = cKDTree(P[sel][gi]).query(P[ci], 3)
            w = 1.0 / np.maximum(d, 1e-6) ** 2; w /= w.sum(1, keepdims=True)
            out[ci] = (Ysel[gi][j] * w[..., None]).sum(1)
        return out
    if method == 'idw':
        from scipy.spatial import cKDTree
        d, j = cKDTree(P[sel]).query(P, 3)
        w = 1.0 / np.maximum(d, 1e-6) ** 2; w /= w.sum(1, keepdims=True)
        return (Ysel[j] * w[..., None]).sum(1)
    if method == 'harmonic':
        u = np.setdiff1d(np.arange(n), sel)
        Y = np.zeros((n, Ysel.shape[1])); Y[sel] = Ysel
        Luu = L[np.ix_(u, u)] + 1e-9 * np.eye(len(u))
        Y[u] = np.linalg.solve(Luu, -L[np.ix_(u, sel)] @ Ysel)
        return Y
    if method == 'bandlimit':
        B = V[:, :K]
        c, *_ = np.linalg.lstsq(B[sel], Ysel, rcond=1e-6)
        return B @ c
    raise ValueError(method)


def compress(name, R, Xd, X, prior_tau=25.0, pat=None):
    """The settle X [S, N, 3] as K guides: spectral energy of the strand field on the plain and the prior-aware
    graph, POD per strand, and guide selection x reconstruction against the full settle."""
    P = R['P']
    Y = strand_signal(X)
    Yn = strand_signal(X, near_mm=48.0)
    prior = strand_signal(Xd, near_mm=40.0)                      # known before any solve: the drawn root lines
    _, L0 = graph(P)
    _, L1 = graph(P, prior=prior, tau=prior_tau)
    m = min(400, len(P) - 1)
    _, V0 = eig(L0, m)
    _, V1 = eig(L1, m)
    Ks = [8, 16, 32, 64, 128, 256]
    rep = dict(strands=len(P))
    # POD (per-strand shape basis): modes for 90/99/99.9% of the variance
    s = np.linalg.svd(Y - Y.mean(0), compute_uv=False) ** 2
    cs = np.cumsum(s) / s.sum()
    rep['pod_modes'] = {str(q): int(np.searchsorted(cs, q) + 1) for q in (0.9, 0.99, 0.999)}
    s = np.linalg.svd(Yn - Yn.mean(0), compute_uv=False) ** 2
    cs = np.cumsum(s) / s.sum()
    rep['pod_modes_root'] = {str(q): int(np.searchsorted(cs, q) + 1) for q in (0.9, 0.99, 0.999)}
    # graph spectral compaction: keep the first K graph modes of the whole strand field
    spec = {}
    for gname, V in (('plain', V0), ('aware', V1)):
        rows = []
        for K in Ks:
            Yr = V[:, :K] @ (V[:, :K].T @ Y)
            e = err_mm(Y, Yr); en = err_mm(Yn, V[:, :K] @ (V[:, :K].T @ Yn))
            rows.append(dict(K=K, mean=float(e.mean()), p95=float(np.percentile(e, 95)), root_mean=float(en.mean())))
        spec[gname] = rows
    rep['spectral'] = spec
    # guides and reconstruction
    combos = [('random', 'idw', V0, L0), ('fps', 'idw', V0, L0), ('fps', 'harmonic', V0, L0),
              ('graph_qr', 'harmonic', V1, L1), ('graph_qr', 'bandlimit', V1, L1), ('fps', 'harmonic_aware', V1, L1),
              ('graph_qr_mirror', 'harmonic', V1, L1), ('graph_qr_mirror', 'bandlimit', V1, L1), ('graph_qr_mirror', 'idw_sided', V1, L1),
              ('graph_qr', 'idw_sided', V1, L1),
              ('pod_qr', 'idw', V0, L0), ('pod_qr', 'gappy', None, None)]
    # the oracle's basis: POD over the strands' roots (the spatial modes of the whole settle). It needs the full
    # settle, so it stands for a library of earlier settles on this head, as Chai et al. 2014 train on simulations
    Ym = Y.mean(0)
    Uo, _, _ = np.linalg.svd(Y - Ym, full_matrices=False)
    res = {}
    maps = {}
    for sm_, rm, V, L in combos:
        rows = []
        for K in Ks:
            sel = select(sm_, K, P, V=V, Y=Y, pat=pat)
            rmeth = 'harmonic' if rm == 'harmonic_aware' else rm
            if rm == 'gappy':
                # each strand's POD coefficient field over the roots: the modes are the columns of Uo (one per mode)
                Ys = Y[sel]
                B = Uo[:, :K]
                c, *_ = np.linalg.lstsq(B[sel], Ys - Ym, rcond=1e-6)
                Yr = Ym + B @ c
            elif rm == 'idw_sided':
                Yr = reconstruct('idw', sel, Y[sel], P, side=part_side(P, pat))
            else:
                Yr = reconstruct(rmeth, sel, Y[sel], P, L=L, V=V, K=K)
            e = err_mm(Y, Yr)
            Ynr = Yr.reshape(len(P), -1, 3)[:, :Yn.shape[1] // 3].reshape(len(P), -1)
            en = err_mm(Yn, Ynr)
            rows.append(dict(K=K, mean=float(e.mean()), p95=float(np.percentile(e, 95)), max=float(e.max()),
                             root_mean=float(en.mean()), root_p95=float(np.percentile(en, 95))))
            if K == 64:
                maps['%s+%s' % (sm_, rm)] = (e, sel)
        res['%s+%s' % (sm_, rm)] = rows
    rep['guides'] = res
    return rep, maps, dict(V0=V0[:, :8], V1=V1[:, :8])


def quick_test(head, R, Xd, X, sdf, K, hpg_full):
    """The workflow being proposed: hang only K guides (chosen before any solve, from the prior-aware graph), each
    carrying N/K guides' hair so the fill is the same, then fill in the rest; compared against the full hang."""
    P = R['P']
    prior = strand_signal(Xd, near_mm=40.0)
    _, L1 = graph(P, prior=prior, tau=25.0)
    _, V1 = eig(L1, K)
    sel = select('graph_qr', K, P, V=V1)
    t = time.time()
    Xk, _ = hang(Xd[sel], sdf, np.full(K, hpg_full * len(P) / K))
    tk = time.time() - t
    Y = strand_signal(X)
    Yr = reconstruct('harmonic', sel, strand_signal(Xk), P, L=L1)
    e = err_mm(Y, Yr)
    Yn = strand_signal(X, 48.0); Ynr = Yr.reshape(len(P), -1, 3)[:, :Yn.shape[1] // 3].reshape(len(P), -1)
    en = err_mm(Yn, Ynr)
    return dict(K=K, seconds=round(tk, 1), mean=float(e.mean()), p95=float(np.percentile(e, 95)),
                root_mean=float(en.mean()), root_p95=float(np.percentile(en, 95))), Yr


# ------------------------------------------------------------------------------------------------ drawing
def draw_fields(F, R, names, out):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    P, N = R['P'], R['N']
    x, y = chart(P)
    fig, axs = plt.subplots(2, (len(names) + 1) // 2, figsize=(4.2 * ((len(names) + 1) // 2), 9), squeeze=False)
    for ax, nm in zip(axs.ravel(), names):
        pat = PATTERNS[nm]
        g = growth(P, N, pat)
        c, side = comb(P, N, pat, g)
        tr, tb = frame(P, N)
        xb = np.arctan2(y, x)
        def chart_vec(v):
            a = np.arctan2((v * tb).sum(1), (v * tr).sum(1)) + xb
            return np.cos(a), np.sin(a)
        gu, gv = chart_vec(g)
        ax.quiver(x, -y, gu, -gv, color='#555', scale=45, width=0.0035, headwidth=3)
        cu, cv = chart_vec(c)
        disagree = np.degrees(np.arccos(np.clip((g * c).sum(1), -1, 1)))
        sc = ax.scatter(x, -y, c=disagree, s=6, cmap='magma', vmin=0, vmax=180, alpha=0.6)
        kind, x0, amp, lam = pat['part']
        yy = np.linspace(PART_FRONT_Y, PART_END_Y, 300)
        ax.plot(part_x(kind, x0, amp, lam, yy), -yy, color='#1f9e89', lw=2)
        for cx, cy, idx, spin, r in pat['crit']:
            ax.plot(cx, -cy, 'o' if idx > 0 else 'x', ms=10, mfc='none', mec='#d62728' if idx > 0 else '#1f77b4', mew=2)
        ax.set_title('%s  (index sum %+d)' % (nm, sum(c_[2] for c_ in pat['crit'])))
        ax.set_aspect('equal'); ax.set_xlim(-150, 150); ax.set_ylim(-170, 150)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axs.ravel()[len(names):]:
        ax.axis('off')
    fig.colorbar(sc, ax=axs, shrink=0.6, label='angle between growth and comb (deg)')
    fig.suptitle('Root fields seen from above (front at the top, character\'s right on the left). Arrows: growth. '
                 'Colour: how far the comb turns the hair off its growth. Green: part. o whorl (+1), x saddle (-1)')
    fig.savefig(out, dpi=90); plt.close(fig)


def draw_settle(results, names, out):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    views = [('front', (0, 2), 1), ('side (right)', (1, 2), 1), ('back', (0, 2), -1), ('top', (0, 1), 1)]
    fig, axs = plt.subplots(len(names), 4, figsize=(13, 3.6 * len(names)), squeeze=False)
    for r, nm in enumerate(names):
        X = results[nm]['X']
        for c, (vn, (a, b), fl) in enumerate(views):
            ax = axs[r, c]
            Xs = X[::2]
            if vn == 'back':
                order = np.argsort(-Xs[:, 0, 1])
            elif vn == 'front':
                order = np.argsort(Xs[:, 0, 1])
            elif vn.startswith('side'):
                order = np.argsort(-Xs[:, 0, 0])
            else:
                order = np.argsort(Xs[:, :, 2].mean(1))
            for k in order:
                ax.plot(fl * Xs[k, :, a], Xs[k, :, b] if vn != 'top' else -Xs[k, :, b], lw=0.35,
                        color=plt.cm.twilight((Xs[k, 0, 0] + 0.5) % 1.0))
            ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(vn)
        axs[r, 0].set_ylabel(nm, fontsize=13)
    fig.tight_layout(); fig.savefig(out, dpi=80); plt.close(fig)


def draw_lift(results, R, names, out):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x, y = chart(R['P'])
    fig, axs = plt.subplots(2, (len(names) + 1) // 2, figsize=(4.2 * ((len(names) + 1) // 2), 9), squeeze=False)
    for ax, nm in zip(axs.ravel(), names):
        h = results[nm]['lift'][:, 1]
        sc = ax.scatter(x, -y, c=h, s=14, cmap='viridis', vmin=0, vmax=30)
        pat = PATTERNS[nm]; kind, x0, amp, lam = pat['part']
        yy = np.linspace(PART_FRONT_Y, PART_END_Y, 300)
        ax.plot(part_x(kind, x0, amp, lam, yy), -yy, color='w', lw=1)
        top = (np.hypot(x, y) < 110)
        ax.set_title('%s  top p50 %.1f / p95 %.1f mm' % (nm, np.median(h[top]), np.percentile(h[top], 95)))
        ax.set_aspect('equal'); ax.set_xlim(-150, 150); ax.set_ylim(-170, 150); ax.set_xticks([]); ax.set_yticks([])
    for ax in axs.ravel()[len(names):]:
        ax.axis('off')
    fig.colorbar(sc, ax=axs, shrink=0.6, label='height off the skin 20 mm along the hair, after the hang (mm)')
    fig.suptitle('The root settle: how high each hair stands 20 mm from its root (top view, front at the top)')
    fig.savefig(out, dpi=90); plt.close(fig)


def draw_compress(results, R, names, out):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(17, 10))
    cols = plt.cm.tab10
    # 1: spectral compaction, plain vs aware graph
    ax = axs[0, 0]
    for i, nm in enumerate(names):
        c = results[nm]['compress']['spectral']
        ax.plot([r['K'] for r in c['plain']], [r['mean'] for r in c['plain']], '--', color=cols(i))
        ax.plot([r['K'] for r in c['aware']], [r['mean'] for r in c['aware']], '-', color=cols(i), label=nm)
    ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xlabel('graph modes kept'); ax.set_ylabel('mean error (mm)')
    ax.set_title('Spectral compaction: first K Laplacian modes\n(dashed plain graph, solid part- and whorl-aware graph)')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    # 2-3: guides x reconstruction, averaged over patterns, whole strand and near the root
    for ax, key, ttl in ((axs[0, 1], 'mean', 'whole strand'), (axs[0, 2], 'root_mean', 'first 48 mm (root settle)')):
        combos = list(results[names[0]]['compress']['guides'].keys())
        for j, cb in enumerate(combos):
            Ks = [r['K'] for r in results[names[0]]['compress']['guides'][cb]]
            v = np.mean([[r[key] for r in results[nm]['compress']['guides'][cb]] for nm in names], 0)
            ax.plot(Ks, v, 'o-', color=cols(j), label=cb)
        ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xlabel('guides K'); ax.set_ylabel('mean error (mm)')
        ax.set_title('Guides then interpolation, %s\n(mean over the patterns)' % ttl); ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    # 4-6: error maps at K = 64 for the hardest pattern
    worst = max(names, key=lambda nm: results[nm]['compress']['guides']['fps+idw'][3]['mean'])
    x, y = chart(R['P'])
    for ax, cb in zip(axs[1], ('fps+idw', 'graph_qr+harmonic', 'pod_qr+idw')):
        e, sel = results[worst]['maps'][cb]
        sc = ax.scatter(x, -y, c=e, s=12, cmap='inferno', vmin=0, vmax=np.percentile(results[worst]['maps']['fps+idw'][0], 98))
        ax.plot(x[sel], -y[sel], 'c^', ms=5)
        ax.set_title('%s, 64 guides (cyan): %s\nmean %.1f mm' % (worst, cb, e.mean()))
        ax.set_aspect('equal'); ax.set_xlim(-150, 150); ax.set_ylim(-170, 150); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(sc, ax=axs[1].tolist(), shrink=0.7, label='strand error (mm)')
    fig.savefig(out, dpi=85); plt.close(fig)


def draw_diff(results, R, names, out):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x, y = chart(R['P'])
    others = [nm for nm in names if nm != 'straight']
    fig, axs = plt.subplots(2, (len(others) + 1) // 2, figsize=(4.2 * ((len(others) + 1) // 2), 9), squeeze=False)
    for ax, nm in zip(axs.ravel(), others):
        e = results[nm]['diff']
        sc = ax.scatter(x, -y, c=e, s=14, cmap='inferno', vmin=0, vmax=40)
        pat = PATTERNS[nm]; kind, x0, amp, lam = pat['part']
        yy = np.linspace(PART_FRONT_Y, PART_END_Y, 300)
        ax.plot(part_x(kind, x0, amp, lam, yy), -yy, color='c', lw=1)
        for cx, cy, idx, spin, r in pat['crit']:
            ax.plot(cx, -cy, 'o' if idx > 0 else 'x', ms=9, mfc='none', mec='c', mew=1.5)
        ax.set_title('%s: mean %.1f mm, p95 %.1f' % (nm, e.mean(), np.percentile(e, 95)))
        ax.set_aspect('equal'); ax.set_xlim(-150, 150); ax.set_ylim(-170, 150); ax.set_xticks([]); ax.set_yticks([])
    for ax in axs.ravel()[len(others):]:
        ax.axis('off')
    fig.colorbar(sc, ax=axs, shrink=0.6, label='how far the settled strand moved against the straight part (mean node, mm)')
    fig.suptitle('What each root pattern changes in the settle, by root (top view, front at the top)')
    fig.savefig(out, dpi=90); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('out')
    ap.add_argument('--cache', default=None)
    ap.add_argument('--patterns', default=','.join(PATTERNS))
    ap.add_argument('--no-quick-test', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = a.cache or os.path.join(a.out, 'cache')
    names = a.patterns.split(',')
    hk = SC.arr_key(SF.load_head(a.head))
    t0 = time.time()
    F = SC.cached(cache, 'scalp', (hk, SC.file_key(SF.__file__)), lambda: stage_scalp(a.head))
    R = SC.cached(cache, 'roots', (SC.arr_key(F['P'], F['density']), SC.fn_key(stage_roots), GUIDE_MM),
                  lambda: stage_roots(F))
    sdf = SC.cached(cache, 'sdf', (hk, SC.fn_key(stage_sdf)), lambda: stage_sdf(a.head))
    hpg = HAIRS / len(R['P'])
    code = [SC.fn_key(f) for f in (growth, comb, chart, frame, to3d, part_x, _noise, stage_walk)]
    results = {}
    for nm in names:
        pat = PATTERNS[nm]
        wkey = (SC.arr_key(R['P']), repr(pat), code)
        Xd = SC.cached(cache, 'walk_' + nm, wkey, lambda: stage_walk(a.head, R, pat), keep=2)
        dens = np.ones(len(R['P']))
        if 'noise' in pat:
            x, y = chart(R['P'])
            dens = np.clip(1 + pat['noise']['dens'] * _noise(x, y, pat['noise']['corr_mm'], pat['noise']['seed'] + 11), 0.4, 1.6)
        hk2 = (SC.arr_key(Xd, dens), SC.fn_key(hang), SC.file_key(HR.__file__))
        X, hrep = SC.cached(cache, 'hang_' + nm, hk2, lambda: hang(Xd, sdf, hpg * dens), keep=2)
        lift = lift_of(a.head, X)
        comp, maps, modes = compress(nm, R, Xd, X, pat=pat)
        results[nm] = dict(X=X, Xd=Xd, lift=lift, hang=hrep, compress=comp, maps=maps)
        if not a.no_quick_test:
            qt = []
            for K in (64, 128):
                q, _ = SC.cached(cache, 'quick_%s_%d' % (nm, K), (hk2, K, SC.fn_key(quick_test), SC.fn_key(graph)),
                                 lambda: quick_test(a.head, R, Xd, X, sdf, K, hpg))
                qt.append(q)
            comp['quick_test'] = qt
        print(nm, json.dumps(dict(pod=comp['pod_modes'], idw64=comp['guides']['fps+idw'][3],
                                  aware64=comp['guides']['graph_qr+harmonic'][3])), file=sys.stderr)
    # how each pattern moves the settle against the straight part: per strand, mean node distance (whole strand and
    # root settle), and how many tips cross to the other side of the head
    extra = {}
    if 'straight' in results:
        Yb, Ynb = strand_signal(results['straight']['X']), strand_signal(results['straight']['X'], 48.0)
        tb = results['straight']['X'][:, -1, 0]
        for nm in names:
            e = err_mm(Yb, strand_signal(results[nm]['X'])); en = err_mm(Ynb, strand_signal(results[nm]['X'], 48.0))
            results[nm]['diff'] = e
            extra.setdefault(nm, {})['vs_straight'] = dict(
                mean=round(float(e.mean()), 2), p95=round(float(np.percentile(e, 95)), 1),
                moved_over_10mm=int((e > 10).sum()), root_mean=round(float(en.mean()), 2),
                root_p95=round(float(np.percentile(en, 95)), 1),
                tips_switch_side=int((np.sign(tb) != np.sign(results[nm]['X'][:, -1, 0]))[np.abs(tb) > 0.02].sum()))
        draw_diff(results, R, names, os.path.join(a.out, 'diff.png'))
    # a library of settles: the spatial POD modes of the OTHER patterns' settles (same roots), guides by QR on those
    # modes, the left-out pattern filled in by gappy POD. This is the honest version of pod_qr+gappy, which is
    # trained on the very settle it reconstructs
    if len(names) > 2:
        Ys = {nm: strand_signal(results[nm]['X']) for nm in names}
        for nm in names:
            lib = np.hstack([Ys[o] - Ys[o].mean(0) for o in names if o != nm])
            U, sv, _ = np.linalg.svd(lib, full_matrices=False)
            rows = []
            for K in (16, 32, 64, 128):
                import scipy.linalg as sl
                # (a constant column for the field's mean, then the library's modes; half as many modes as guides,
                # so the fit is a least squares, not an exact and ill-conditioned solve)
                B = np.c_[np.ones(len(U)) / np.sqrt(len(U)), U[:, :K // 2 - 1]]
                _, _, piv = sl.qr(B.T, pivoting=True, mode='economic')
                sel = np.r_[piv[:B.shape[1]], np.setdiff1d(select('fps', K, R['P']), piv[:B.shape[1]])][:K]
                Y = Ys[nm]
                c, *_ = np.linalg.lstsq(B[sel], Y[sel], rcond=1e-6)
                Yr = B @ c
                e = err_mm(Y, Yr)
                Ynr = Yr.reshape(len(Y), -1, 3)[:, :13].reshape(len(Y), -1)
                en = err_mm(strand_signal(results[nm]['X'], 48.0), Ynr)
                rows.append(dict(K=K, mean=round(float(e.mean()), 2), p95=round(float(np.percentile(e, 95)), 1),
                                 root_mean=round(float(en.mean()), 2)))
            extra.setdefault(nm, {})['library_gappy'] = rows
            print(nm, 'library', rows, file=sys.stderr)
    draw_fields(F, R, names, os.path.join(a.out, 'fields.png'))
    draw_settle(results, names, os.path.join(a.out, 'settle.png'))
    draw_lift(results, R, names, os.path.join(a.out, 'lift.png'))
    draw_compress(results, R, names, os.path.join(a.out, 'compress.png'))
    rep = dict(guides=len(R['P']), hairs_per_guide=round(hpg, 1), stages=SC.report(), seconds=round(time.time() - t0, 1),
               patterns={nm: dict(hang=results[nm]['hang'],
                                  lift_top_mm=dict(zip(('at10', 'at20', 'at40'),
                                                       np.round(np.median(results[nm]['lift'][np.hypot(*chart(R['P'])) < 110], 0), 2).tolist())),
                                  lift_top_p95_mm=np.round(np.percentile(results[nm]['lift'][np.hypot(*chart(R['P'])) < 110], 95, 0), 2).tolist(),
                                  compress=results[nm]['compress'], **extra.get(nm, {})) for nm in names})
    json.dump(rep, open(os.path.join(a.out, 'study.json'), 'w'), indent=1)
    print(json.dumps(rep['stages']), file=sys.stderr)


if __name__ == '__main__':
    main()
