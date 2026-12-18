"""Hang rods: where hair comes to REST. Every strand a rod hung from its root under gravity, on the body, among the others.

Why: a styled section's way over the body was being drawn (a sheet held at set points on the cheek, the neck, the
collarbone). A drawn path is right only where its author looked. Hair has no path: it has a root, a length, a
stiffness and a weight, and it lies where those and the body leave it. Which hair ends up in front of the shoulder,
how it follows the neck, how wide a section lies on the chest are RESULTS of the rest state, never inputs.

The model (the shared pattern of the hair statics literature):
  - a strand is a chain of nodes a fixed step apart (inextensible), pinned at its first two nodes (the root and the
    direction it leaves along), bent by its weight against a bending stiffness toward its rest shape. The rest shape
    is straight unless one is given; given the styled shape as rest, the strand keeps the style under gravity
    (Takahashi and Batty 2024/2025, "Rest Shape Optimization for Sag-Free Discrete Elastic Rods", arXiv 2409.12362 and
    2412.16461: the rest shape is what holds a groom against gravity; stiffening the hair instead makes it wiry);
  - body contact: a signed distance field of the body; a node nearer the skin than its clearance is put back out
    along the field's gradient (Stuyck et al. 2024, "Quaffure", arXiv 2412.10061: a penalty on the signed distance
    below a minimum clearance), and a node in contact loses a share of its slide along the skin (friction: without it
    a draped section slides off the shoulder, the lowest state being all of it hanging behind);
  - hair on hair: the hair's fill of space (hair volume per volume, on a grid) is held under a rest fill; where it
    is over, nodes move down the fill's gradient (Quaffure's density term, after Bando et al.'s SPH hair). This is
    what gives a section its thickness and width and stacks one layer on another: hair already at rest is passed in
    as a fixed fill (`under`), and what is hung next lies on it;
  - the rest state is found by damped relaxation: each pass moves every node by gravity and its bending pull, then
    restores the lengths from the root down and resolves contact (position based, the velocities damped: the
    quasi-static use of XPBD that Quaffure compares against).

    sdf = body_field(inside, lo, hi, voxel)            # inside(X [k, 3]) -> bool; a true signed distance by transform
    X, rep = solve(X0, n, sdf, hairs=..., rest=None, under=None, ...)
      X0 [S, N, 3]   the start: each strand at its step, nodes 0 and 1 its root and leaving direction (pinned)
      n [S]          nodes each strand has (its length; the rest of its row is ignored)
      hairs [S]      how many hairs each strand stands for (the fill's weight)
      rest [S, N, 3] the rest shape (None: straight)
      under          (X [k, 3], hair volume per point) already at rest: a fixed fill the strands lie on
      hold           (node per strand [S], point per strand [S, 3], passes): the stylist's hand. A section brought
                     somewhere and let go: that node is kept at that point for the first passes while the rest of the
                     strand settles on the body, then freed. Hair only falls; where it was laid is the styling
      styled         (target [S, N, 3], weight [S, N] in 0..1): the SET. Each node is drawn to its styled place by its
                     weight every pass: 1 holds it there, 0 leaves it free. Weight the first 45 mm from the root,
                     what a blow-dried set holds, falling to 0 (Iben et al. 2019, a soft constraint to the groom)
      floor          (height [S, N], weight): each node is kept at least this far off the skin: the groom's volume
                     on the head, which the fill's grid is too coarse to hold (Iben et al.'s scalp-relative constraint,
                     one-sided: the hair may stand higher)
      comb           (direction per strand [S, 3], pull in steps per pass, passes, share): the comb. The last share of
                     each strand is drawn along its direction for the first passes, the strand coming taut over
                     whatever lies between, then let go. A fifth entry (normal [3], offset) stops the draw for a
                     strand once its tip is past that plane: brought as far as there and no farther, it keeps its slack
      cohere         (group per strand [S] int, weight [S, N] in 0..1): the SPRAY. A set section's hairs move as one:
                     each node is drawn by its weight to its rest place (rest, else X0) moved by its group's mean
                     displacement from rest at that node, so the group keeps its set shape across and its hairs do not
                     part, while the group as a whole hangs (wave_set.py: the stylist's two shots of firm hold on each
                     curl before it cools)
    Report: passes, moved_mm (last pass, the largest node step: over 0.5 is not at rest), inside (nodes under the
    skin), on_body, fill_max against fill_rest, stretch (segment length off the step, worst), bend radius (min, p1).

Trouble looks like: moved_mm over 0.5 (raise passes), inside over 0 (raise contact passes or lower the step), stretch
over 2% (raise the length passes), a section that lies as a rope (fill_rest too high: hair packs tighter than it does).

Constants are DRAFT unless cited: hair 70 um across (Robbins, Chemical and Physical Behavior of Human Hair, ch. 9).
"""
import os

import numpy as np
from scipy import ndimage as ndi

HAIR_AREA_MM2 = np.pi * 0.035 ** 2          # one hair's cross-section (70 um, Robbins ch. 9)


def body_field(inside, lo, hi, voxel):
    """A signed distance field of the body on a grid (positive outside), from an inside test: the distance transform
    of the inside mask and of its complement. Returns dict(d, lo, voxel) for `_sample`."""
    ax = [np.arange(lo[c], hi[c] + voxel, voxel) for c in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    m = np.concatenate([inside(G[i:i + 400000]) for i in range(0, len(G), 400000)]).reshape([len(a) for a in ax])
    d = (ndi.distance_transform_edt(~m) - ndi.distance_transform_edt(m)) * voxel
    d = ndi.gaussian_filter(d - np.sign(d) * 0.5 * voxel, 0.7)       # (the half voxel between a cell's centre and its face)
    return dict(d=d.astype(np.float32), lo=np.asarray(lo, float), voxel=float(voxel))


def _sample(f, X, grid=None):
    """The field's value and its gradient at X [k, 3], trilinear (the gradient's grids are made once per field)."""
    q = ((X - f['lo']) / f['voxel']).T
    if grid is None:
        if 'g' not in f:
            f['g'] = [a.astype(np.float32) for a in np.gradient(f['d'])]
        g, gg = f['d'], f['g']
    else:
        g, gg = grid, np.gradient(grid)
    v = ndi.map_coordinates(g, q, order=1, mode='nearest')
    gr = np.stack([ndi.map_coordinates(a, q, order=1, mode='nearest') for a in gg], 1)
    return v, gr


def _lengths(X, n, seg, pin=2, newton=2, final=True, w=None):
    """Each segment back to its length, with the TENSION solved along the whole strand at once: the segments' length
    constraints linearised, their multipliers (the tensions) found from the strand's tridiagonal system, the pinned
    root taking whatever is pulled on it (Thomas' algorithm, all strands together). A taut stretch hanging from the
    root is then carried by the root, and the weight of a part hanging in front of the shoulder holds against the
    part behind. (Restoring from the root down alone, a node never feels the one below; a few local sweeps instead
    left the hanging stretch's weight on the shoulder: both dragged a draped section back off it.) Then once from the
    root down for what is left, so the lengths are exact."""
    S, N, _ = X.shape
    w = np.ones((S, N)) if w is None else w.copy()                      # (how freely each node moves under tension: a
    w[:, :pin] = 0.0                                                    #  node held by friction on the skin moves little)
    for _ in range(newton):
        d = X[:, pin:] - X[:, pin - 1:-1]                               # segments pin-1 .. N-2
        L = np.maximum(np.linalg.norm(d, axis=2), 1e-12); u = d / L[..., None]
        C = L - seg; m = C.shape[1]
        wa = w[:, pin - 1:-1]; wb = w[:, pin:]
        dia = wa + wb + 1e-9
        off = -(u[:, :-1] * u[:, 1:]).sum(2) * wb[:, :-1]               # couples segment k and k+1 through their shared node
        cp = np.zeros((S, m)); dp = np.zeros((S, m))
        cp[:, 0] = off[:, 0] / dia[:, 0]; dp[:, 0] = C[:, 0] / dia[:, 0]
        for k in range(1, m):
            den = dia[:, k] - off[:, k - 1] * cp[:, k - 1]
            if k < m - 1:
                cp[:, k] = off[:, k] / den
            dp[:, k] = (C[:, k] - off[:, k - 1] * dp[:, k - 1]) / den
        lam = np.zeros((S, m)); lam[:, -1] = dp[:, -1]
        for k in range(m - 2, -1, -1):
            lam[:, k] = dp[:, k] - cp[:, k] * lam[:, k + 1]
        mv = u * lam[..., None]
        X[:, pin - 1:-1] += mv * wa[..., None]
        X[:, pin:] -= mv * wb[..., None]
    if final:
        for i in range(pin, N):
            d = X[:, i] - X[:, i - 1]
            L = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
            X[:, i] = X[:, i - 1] + d / L * seg
    return X


def solve(X0, n, sdf, seg, hairs=None, rest=None, under=None, passes=1500, gravity=0.05, bend=0.6, bend_tip=0.1,
          clear=0.012, friction=0.6, damp=0.5, fill_rest=0.03, fill_voxel=0.03, fill_push=0.5, fill_every=4,
          mm=1.0 / 219.0, tol_mm=0.05, hold=None, comb=None, stick=0.05, styled=None, floor=None, log=None, final_lengths=0, cohere=None,
          backend=None):
    """See the module's docstring. Lengths are in the caller's units (mm: how many of them one mm is).
    backend: 'python' (this loop, the reference) or 'rust' (rods_rs/, the same passes compiled); None: BACKEND."""
    X = np.array(X0, float); S, N, _ = X.shape
    n = np.asarray(n, int)
    live = np.arange(N)[None] < n[:, None]                              # [S, N]
    hairs = np.ones(S) if hairs is None else np.asarray(hairs, float)
    # the bending pull along the strand: stiff where it leaves the root (a root holds its direction), soft at the tip
    t = np.arange(N)[None] / np.maximum(n[:, None] - 1, 1)
    kb = (bend_tip + (bend - bend_tip) * np.exp(-t * 6.0))[..., None]
    R2 = None if rest is None else rest[:, 2:] - 2 * rest[:, 1:-1] + rest[:, :-2]     # (the rest shape's bend at each node)
    V = np.zeros_like(X); rep = {}
    # the fill's grid
    lo = sdf['lo']; shape = np.array(sdf['d'].shape); hi = lo + (shape - 1) * sdf['voxel']
    gs = np.maximum(((hi - lo) / fill_voxel).astype(int) + 1, 2)
    vol_node = hairs[:, None] * HAIR_AREA_MM2 * (seg / mm) * np.ones((1, N))          # mm3 of hair at a node
    vox_mm3 = (fill_voxel / mm) ** 3

    def fill_of(P, w):
        ix = np.clip(((P - lo) / fill_voxel + 0.5).astype(int), 0, gs - 1)
        g = np.zeros(gs); np.add.at(g, (ix[:, 0], ix[:, 1], ix[:, 2]), w)
        return g / vox_mm3
    base = 0.0
    if under is not None:
        base = fill_of(np.asarray(under[0], float), np.asarray(under[1], float))
    ff = dict(lo=lo, voxel=fill_voxel); push = np.zeros_like(X); moved = 0.0
    restc = None if cohere is None else (np.array(rest if rest is not None else X0, float))
    it = -1; bk = _backend(backend)
    if bk == 'rust':
        X, it, moved, rep = _solve_rust(X0, n, sdf, seg, hairs, under, R2, kb, styled, comb, hold, floor, cohere, restc,
                                        passes, gravity, clear, friction, damp, fill_rest, fill_voxel, fill_push,
                                        fill_every, mm, tol_mm, stick)
    for it in (range(int(passes)) if bk == 'python' else ()):          # (the reference loop)
        Xo = X.copy()
        X = X + damp * V
        X[..., 2] -= gravity * seg * live
        if comb is not None and it < comb[2]:                           # (the comb: the strand's end drawn one way, then let go)
            go = np.ones(S)
            if len(comb) > 4:                                           # (drawn only as far as a plane: normal, offset)
                tip = X[np.arange(S), n - 1]
                go = ((tip * comb[4][0]).sum(1) < comb[4][1]).astype(float)
            X += comb[0][:, None, :] * (comb[1] * seg * (t > 1 - comb[3]) * live * go[:, None])[..., None]
        # bending: each node toward the middle of its neighbours, less its rest bend (a smoothing step, stable at any
        # stiffness up to 1; the lengths are restored after)
        mid = 0.5 * (X[:, 2:] + X[:, :-2]) - (0.0 if R2 is None else 0.5 * R2)
        X[:, 1:-1] += kb[:, 1:-1] * (mid - X[:, 1:-1]) * live[:, 2:, None]
        # hair on hair
        if fill_rest and it % int(fill_every) == 0:
            F_ = fill_of(X[live], vol_node[live]) + base
            Fs = ndi.gaussian_filter(F_, 1.0)
            ex = np.maximum(Fs - fill_rest, 0.0)
            _, gr = _sample(ff, X.reshape(-1, 3), ex)
            push = -(gr / max(fill_rest, 1e-9)).reshape(S, N, 3) * fill_push * fill_voxel
            pn = np.linalg.norm(push, axis=2, keepdims=True)
            push = push * np.minimum(1.0, 0.5 * seg / np.maximum(pn, 1e-12))
            rep['fill_max'] = float(Fs.max())
        X += push * live[..., None]
        if styled is not None:                                           # (the set: each node drawn to its styled place by its weight)
            X += (styled[0] - X) * (styled[1] * live)[..., None]
        if cohere is not None:                                           # (the spray: a section's hairs held together as set)
            gid_, wc_ = cohere
            ng_ = int(gid_.max()) + 1
            cnt = np.zeros((ng_, N)); np.add.at(cnt, gid_, live.astype(float))
            off = X - restc
            mo = np.zeros((ng_, N, 3)); np.add.at(mo, gid_, off * live[..., None])
            mo /= np.maximum(cnt, 1)[..., None]
            X += (restc + mo[gid_] - X) * (wc_ * live)[..., None]
        if floor is not None:                                            # (the groom's volume: no nearer the skin than its height)
            d_, g_ = _sample(sdf, X.reshape(-1, 3))
            d_ = d_.reshape(S, N); g_ = g_.reshape(S, N, 3); g_ = g_ / np.maximum(np.linalg.norm(g_, axis=2, keepdims=True), 1e-9)
            X += g_ * (floor[1] * np.maximum(floor[0] - d_, 0.0) * live)[..., None]
        X[:, :2] = X0[:, :2]
        if hold is not None and it < hold[2]:                          # (the hand: a node of each strand kept where it was laid)
            X[np.arange(S), hold[0]] = hold[1]
        X = _lengths(X, n, seg, final=False)
        d, g = _sample(sdf, X.reshape(-1, 3))
        d = d.reshape(S, N); g = g.reshape(S, N, 3)
        g = g / np.maximum(np.linalg.norm(g, axis=2, keepdims=True), 1e-9)
        hit = (d < clear) & live; hit[:, :2] = False
        pen = np.maximum(clear - d, 0) * hit
        X += g * pen[..., None]
        # friction (Coulomb): a node pressed into the skin by pen gives up its slide along the skin, up to
        # friction x pen. On a steep face the press is slight and the hair slides down; on the shoulder it holds
        sl = X - Xo; sl_t = sl - g * (sl * g).sum(2, keepdims=True)
        sn = np.maximum(np.linalg.norm(sl_t, axis=2), 1e-12)
        X -= sl_t * (np.minimum(1.0, friction * pen / sn) * hit)[..., None]
        # (friction against the strand's own tension: a node resting on an upward face of the body is held there, and
        # the tension solve moves it only by `stick` of what it moves a free node. Without this the weight hanging in
        # front drew every draped strand into a taut straight line from the root to the shoulder)
        combing = comb is not None and it < comb[2]                      # (the comb overcomes friction: no hold while it draws)
        wn = 1.0 - (0.0 if combing else 1.0 - stick) * hit * np.clip(g[..., 2], 0.0, 1.0)
        X = _lengths(X, n, seg, newton=3, final=False, w=wn)
        V = (X - Xo) * live[..., None]
        moved = float(np.linalg.norm(V, axis=2).max()) / mm
        if it > 50 + (0 if hold is None else hold[2]) + (0 if comb is None else comb[2]) and moved < tol_mm:
            break
    # (final_lengths: the lengths made exact from the root down, then the body pushed out, so many times. The loop's
    # length solve is weighted by friction (`stick`), and where a set held the root against the weight of long hair
    # below it, a held node gave and the segments under it stretched to 2x: 400 of 3,100 strands of the wavy's gravity
    # solve from its steep roots, 2026-12-01. 0: as before)
    for _ in range(int(final_lengths)):
        X = _lengths(X, n, seg, final=True)
        d, g = _sample(sdf, X.reshape(-1, 3))
        d = d.reshape(S, N); g = g.reshape(S, N, 3); g = g / np.maximum(np.linalg.norm(g, axis=2, keepdims=True), 1e-9)
        pen = np.maximum(clear - d, 0) * live; pen[:, :2] = 0
        X += g * pen[..., None]
    d, _ = _sample(sdf, X.reshape(-1, 3)); d = d.reshape(S, N)
    sl = np.linalg.norm(np.diff(X, axis=1), axis=2)
    d1 = np.diff(X, axis=1); d2 = np.diff(X, 2, axis=1)
    k = np.linalg.norm(np.cross(d1[:, :-1], d2), axis=2) / np.maximum(np.linalg.norm(d1[:, :-1], axis=2) ** 3, 1e-12)
    Rm = (1.0 / np.maximum(k, 1e-9))[live[:, 2:]] / mm
    rep.update(strands=S, passes=it + 1, moved_mm=round(moved, 3), inside=int(((d < 0) & live).sum()),
               on_body=int(((d < clear * 1.2) & live).sum()), fill_rest=fill_rest,
               stretch_worst=float(np.abs(sl[live[:, 1:]] / seg - 1).max()),
               bend_radius_mm_min=float(Rm.min()), bend_radius_mm_p1=float(np.percentile(Rm, 1)))
    if log:
        log('hang_rods %s' % rep)
    return X, rep


# The backend (2026-12-18, "Speed up hair solvers with Rust"): the same passes compiled in Rust (rods_rs/, built with
# maturin into the `hair_rods` module), strands on all cores. HAIR_RODS_BACKEND=python|rust|auto picks it when the
# caller does not (clamped_rods reads the same switch); auto takes Rust when the module is installed. The Python loop
# stays the reference: rods_rs/check.py runs both on the same inputs (docs/hair/rust-solvers.md).
BACKEND = os.environ.get('HAIR_RODS_BACKEND', 'auto')


def _backend(b=None):
    b = b or BACKEND
    if b == 'auto':
        try:
            import hair_rods  # noqa: F401
            return 'rust'
        except ImportError:
            return 'python'
    if b not in ('python', 'rust'):
        raise ValueError('backend: python, rust or auto, not %r' % b)
    return b


def _solve_rust(X0, n, sdf, seg, hairs, under, R2, kb, styled, comb, hold, floor, cohere, restc, passes, gravity, clear,
                friction, damp, fill_rest, fill_voxel, fill_push, fill_every, mm, tol_mm, stick):
    """solve's loop in Rust (hair_rods.solve_chain). Returns X, the last pass's index, moved_mm and the report so far."""
    import hair_rods
    X0 = np.ascontiguousarray(X0, float); S, N, _ = X0.shape
    c64 = lambda a: np.ascontiguousarray(a, float)
    up = np.zeros((0, 3)) if under is None else c64(under[0])
    uw = np.zeros(0) if under is None else c64(under[1])
    st_t = st_w = None
    if styled is not None:
        st_t = c64(np.broadcast_to(np.asarray(styled[0], float), X0.shape)); st_w = c64(np.broadcast_to(np.asarray(styled[1], float), (S, N)))
    cb = None
    if comb is not None:
        nrm, off = (None, 0.0) if len(comb) <= 4 else ([float(v) for v in comb[4][0]], float(comb[4][1]))
        cb = (c64(np.broadcast_to(comb[0], (S, 3))), float(comb[1]), int(comb[2]), float(comb[3]), nrm, off)
    hd = None if hold is None else (np.asarray(hold[0], np.int64), c64(np.broadcast_to(hold[1], (S, 3))), int(hold[2]))
    fl = None if floor is None else (c64(np.broadcast_to(floor[0], (S, N))), float(floor[1]))
    co = None if cohere is None else (np.asarray(cohere[0], np.int64), c64(np.broadcast_to(cohere[1], (S, N))), c64(restc))
    out, it1, moved, fmax, t_fill, t_str = hair_rods.solve_chain(
        X0, np.asarray(n, np.int64), np.ascontiguousarray(sdf['d'], np.float32), [float(v) for v in sdf['lo']],
        float(sdf['voxel']), c64(hairs), up, uw, st_t, st_w, float(seg), int(passes), float(gravity), float(clear),
        float(friction), float(damp), float(fill_rest or 0.0), float(fill_voxel), float(fill_push), int(fill_every),
        float(mm), float(tol_mm), float(stick), c64(kb[..., 0]), None if R2 is None else c64(0.5 * R2), cb, hd, fl, co)
    rep = {'backend': 'rust', 'seconds_fill': round(t_fill, 2), 'seconds_strands': round(t_str, 2)}
    if fmax is not None:
        rep['fill_max'] = fmax
    return out, it1 - 1, moved, rep
